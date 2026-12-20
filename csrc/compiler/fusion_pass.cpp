#include <algorithm>
#include <numeric>
#include <set>

#include "compiler/ir.hpp"
#include "ops/gemm.hpp"

namespace tf::compiler {

namespace {

constexpr int kDrop = -1;

struct Usage {
  std::vector<std::vector<int>> users;  // distinct consumer nodes per node
  std::vector<bool> is_output;

  [[nodiscard]] int count(int node) const {
    return static_cast<int>(users[static_cast<std::size_t>(node)].size()) + (is_output[static_cast<std::size_t>(node)] ? 1 : 0);
  }
};

Usage analyze(const Graph& graph) {
  Usage u;
  u.users.resize(graph.nodes.size());
  u.is_output.assign(graph.nodes.size(), false);
  for (std::size_t i = 0; i < graph.nodes.size(); ++i) {
    for (int in : graph.nodes[i].inputs) {
      auto& list = u.users[static_cast<std::size_t>(in)];
      if (std::find(list.begin(), list.end(), static_cast<int>(i)) == list.end()) list.push_back(static_cast<int>(i));
    }
  }
  for (int out : graph.outputs) u.is_output[static_cast<std::size_t>(out)] = true;
  return u;
}

// Emits a rewritten graph. `rewrite(i, remap)` returns the replacement for old
// node i: nullopt keeps it unchanged, a node substitutes it, and setting
// remap[i] itself to an earlier node (an alias) drops it.
template <class Rewrite>
void rebuild(Graph& graph, Rewrite&& rewrite) {
  const std::size_t n = graph.nodes.size();
  std::vector<int> remap(n, kDrop);
  std::vector<Node> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::optional<Node> replacement;
    bool handled = rewrite(static_cast<int>(i), remap, replacement);
    if (handled && !replacement) continue;  // dropped or aliased (rewrite set remap[i])
    // Copy, don't move: later rewrite callbacks may still inspect earlier original nodes.
    Node node = replacement ? std::move(*replacement) : graph.nodes[i];
    if (!replacement) {
      for (int& in : node.inputs) in = remap[static_cast<std::size_t>(in)];
    }
    remap[i] = static_cast<int>(out.size());
    out.push_back(std::move(node));
  }
  graph.nodes = std::move(out);
  for (int& in : graph.inputs) in = remap[static_cast<std::size_t>(in)];
  for (int& o : graph.outputs) o = remap[static_cast<std::size_t>(o)];
}

bool is_identity_permutation(const std::vector<std::int64_t>& dims) {
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (dims[i] != static_cast<std::int64_t>(i)) return false;
  }
  return true;
}

ops::EwOp to_ew(OpKind op) {
  switch (op) {
    case OpKind::Add: return ops::EwOp::Add;
    case OpKind::Sub: return ops::EwOp::Sub;
    case OpKind::Mul: return ops::EwOp::Mul;
    case OpKind::Div: return ops::EwOp::Div;
    case OpKind::Neg: return ops::EwOp::Neg;
    case OpKind::Exp: return ops::EwOp::Exp;
    case OpKind::Log: return ops::EwOp::Log;
    case OpKind::Tanh: return ops::EwOp::Tanh;
    case OpKind::Relu: return ops::EwOp::Relu;
    case OpKind::Silu: return ops::EwOp::Silu;
    default: return ops::EwOp::Gelu;
  }
}

bool to_activation(OpKind op, ops::Activation& act) {
  switch (op) {
    case OpKind::Relu: act = ops::Activation::Relu; return true;
    case OpKind::Gelu: act = ops::Activation::Gelu; return true;
    case OpKind::Silu: act = ops::Activation::Silu; return true;
    case OpKind::Tanh: act = ops::Activation::Tanh; return true;
    default: return false;
  }
}

}  // namespace

void simplify(Graph& graph, PassStats& stats) {
  // Collapse reshape-of-reshape, then alias view ops that change nothing.
  for (Node& node : graph.nodes) {
    if (node.op != OpKind::Reshape) continue;
    const Node& src = graph.nodes[static_cast<std::size_t>(node.inputs[0])];
    if (src.op == OpKind::Reshape) {
      node.inputs[0] = src.inputs[0];
      ++stats.simplified;
    }
  }
  rebuild(graph, [&](int i, std::vector<int>& remap, std::optional<Node>&) {
    const Node& node = graph.nodes[static_cast<std::size_t>(i)];
    if (node.inputs.empty()) return false;
    const Node& src = graph.nodes[static_cast<std::size_t>(node.inputs[0])];
    const bool identity = (node.op == OpKind::Reshape || node.op == OpKind::Expand) && node.shape == src.shape;
    const bool permute_noop = node.op == OpKind::Permute && is_identity_permutation(node.ints);
    if (!identity && !permute_noop) return false;
    remap[static_cast<std::size_t>(i)] = remap[static_cast<std::size_t>(node.inputs[0])];
    ++stats.simplified;
    return true;
  });
}

void fuse_matmul_bias_act(Graph& graph, PassStats& stats) {
  const Usage usage = analyze(graph);
  const std::size_t n = graph.nodes.size();

  struct Chain {
    int matmul = -1;
    int add = -1;
    int bias = -1;
    int act_node = -1;
    ops::Activation act = ops::Activation::None;
  };
  std::vector<int> absorbed_into(n, kDrop);  // member -> root
  std::vector<Chain> chains(n);
  std::vector<bool> is_root(n, false);

  const auto sole_user = [&](int node) -> int {
    if (usage.count(node) != 1 || usage.is_output[static_cast<std::size_t>(node)]) return -1;
    return usage.users[static_cast<std::size_t>(node)][0];
  };

  for (std::size_t i = 0; i < n; ++i) {
    const Node& mm = graph.nodes[i];
    if (mm.op != OpKind::MatMul || mm.shape.size() != 2) continue;
    if (graph.nodes[static_cast<std::size_t>(mm.inputs[0])].shape.size() != 2 ||
        graph.nodes[static_cast<std::size_t>(mm.inputs[1])].shape.size() != 2) {
      continue;
    }
    Chain chain;
    chain.matmul = static_cast<int>(i);
    int tail = static_cast<int>(i);

    if (const int user = sole_user(tail); user >= 0 && graph.nodes[static_cast<std::size_t>(user)].op == OpKind::Add) {
      const Node& add = graph.nodes[static_cast<std::size_t>(user)];
      const int other = add.inputs[0] == tail ? add.inputs[1] : add.inputs[0];
      const Node& bias = graph.nodes[static_cast<std::size_t>(other)];
      const std::int64_t cols = mm.shape[1];
      const bool row_vector = !bias.shape.empty() && bias.shape.back() == cols && numel_of(bias.shape) == cols;
      if (other != tail && row_vector && bias.dtype == DType::Float32 && add.shape == mm.shape &&
          add.inputs[0] != add.inputs[1]) {
        chain.add = user;
        chain.bias = other;
        tail = user;
      }
    }
    if (const int user = sole_user(tail); user >= 0) {
      ops::Activation act;
      if (to_activation(graph.nodes[static_cast<std::size_t>(user)].op, act)) {
        chain.act_node = user;
        chain.act = act;
        tail = user;
      }
    }
    if (tail == static_cast<int>(i)) continue;

    for (int member : {chain.matmul, chain.add}) {
      if (member >= 0 && member != tail) absorbed_into[static_cast<std::size_t>(member)] = tail;
    }
    is_root[static_cast<std::size_t>(tail)] = true;
    chains[static_cast<std::size_t>(tail)] = chain;
    ++stats.fused_matmul;
  }

  rebuild(graph, [&](int i, std::vector<int>& remap, std::optional<Node>& replacement) {
    const auto ui = static_cast<std::size_t>(i);
    if (absorbed_into[ui] != kDrop) return true;
    if (!is_root[ui]) return false;
    const Chain& c = chains[ui];
    const Node& mm = graph.nodes[static_cast<std::size_t>(c.matmul)];
    Node fused;
    fused.op = OpKind::FusedMatMul;
    fused.inputs = {remap[static_cast<std::size_t>(mm.inputs[0])], remap[static_cast<std::size_t>(mm.inputs[1])]};
    fused.flag = c.bias >= 0;
    if (fused.flag) fused.inputs.push_back(remap[static_cast<std::size_t>(c.bias)]);
    fused.ints = {static_cast<std::int64_t>(c.act)};
    fused.shape = graph.nodes[ui].shape;
    fused.dtype = graph.nodes[ui].dtype;
    replacement = std::move(fused);
    return true;
  });
}

void fuse_elementwise(Graph& graph, PassStats& stats) {
  const Usage usage = analyze(graph);
  const auto n = static_cast<int>(graph.nodes.size());
  const auto node_at = [&](int i) -> const Node& { return graph.nodes[static_cast<std::size_t>(i)]; };

  std::vector<int> absorbed_into(static_cast<std::size_t>(n), kDrop);
  std::vector<std::vector<int>> groups(static_cast<std::size_t>(n));  // root -> sorted members

  const auto external_inputs = [&](const std::vector<int>& members) {
    std::vector<int> externals;
    for (int m : members) {
      for (int in : node_at(m).inputs) {
        if (std::find(members.begin(), members.end(), in) != members.end()) continue;
        if (std::find(externals.begin(), externals.end(), in) == externals.end()) externals.push_back(in);
      }
    }
    return externals;
  };

  for (int root = n - 1; root >= 0; --root) {
    if (!is_elementwise(node_at(root).op) || absorbed_into[static_cast<std::size_t>(root)] != kDrop) continue;
    std::vector<int> members{root};
    for (std::size_t q = 0; q < members.size(); ++q) {
      for (int in : node_at(members[q]).inputs) {
        if (std::find(members.begin(), members.end(), in) != members.end()) continue;
        const Node& producer = node_at(in);
        // Only same-shaped single-consumer producers fuse, so no work is duplicated.
        if (!is_elementwise(producer.op) || usage.count(in) != 1 || absorbed_into[static_cast<std::size_t>(in)] != kDrop ||
            producer.shape != node_at(root).shape || members.size() >= ops::kMaxFusedSteps) {
          continue;
        }
        std::vector<int> tentative = members;
        tentative.push_back(in);
        if (external_inputs(tentative).size() > ops::kMaxFusedInputs) continue;
        members.push_back(in);
      }
    }
    if (members.size() < 2) continue;
    std::sort(members.begin(), members.end());
    for (int m : members) {
      if (m != root) absorbed_into[static_cast<std::size_t>(m)] = root;
    }
    groups[static_cast<std::size_t>(root)] = std::move(members);
    ++stats.fused_elementwise;
    stats.elementwise_absorbed += static_cast<int>(groups[static_cast<std::size_t>(root)].size()) - 1;
  }

  rebuild(graph, [&](int i, std::vector<int>& remap, std::optional<Node>& replacement) {
    const auto ui = static_cast<std::size_t>(i);
    if (absorbed_into[ui] != kDrop) return true;
    if (groups[ui].empty()) return false;
    const std::vector<int>& members = groups[ui];
    const std::vector<int> externals = external_inputs(members);

    const auto reg_of = [&](int node) {
      const auto ext = std::find(externals.begin(), externals.end(), node);
      if (ext != externals.end()) return static_cast<int>(ext - externals.begin());
      const auto mem = std::find(members.begin(), members.end(), node);
      return static_cast<int>(externals.size()) + static_cast<int>(mem - members.begin());
    };
    Node fused;
    fused.op = OpKind::FusedElementwise;
    fused.shape = node_at(i).shape;
    fused.dtype = node_at(i).dtype;
    for (int e : externals) fused.inputs.push_back(remap[static_cast<std::size_t>(e)]);
    for (int m : members) {
      const Node& node = node_at(m);
      const ops::EwOp op = to_ew(node.op);
      fused.program.push_back({op, reg_of(node.inputs[0]), ops::is_unary(op) ? 0 : reg_of(node.inputs[1])});
    }
    replacement = std::move(fused);
    return true;
  });
}

PassStats optimize(Graph& graph) {
  PassStats stats;
  simplify(graph, stats);
  constant_fold(graph, stats);
  eliminate_dead_code(graph, stats);
  fuse_matmul_bias_act(graph, stats);
  fuse_elementwise(graph, stats);
  eliminate_dead_code(graph, stats);
  return stats;
}

}  // namespace tf::compiler
