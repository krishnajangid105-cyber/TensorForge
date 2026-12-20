#include "compiler/ir.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "autograd/functions.hpp"
#include "ops/elementwise.hpp"
#include "ops/gemm.hpp"

namespace tf::compiler {

const char* op_name(OpKind op) {
  switch (op) {
    case OpKind::Input: return "input";
    case OpKind::Constant: return "constant";
    case OpKind::Add: return "add";
    case OpKind::Sub: return "sub";
    case OpKind::Mul: return "mul";
    case OpKind::Div: return "div";
    case OpKind::Neg: return "neg";
    case OpKind::Exp: return "exp";
    case OpKind::Log: return "log";
    case OpKind::Tanh: return "tanh";
    case OpKind::Relu: return "relu";
    case OpKind::Silu: return "silu";
    case OpKind::Gelu: return "gelu";
    case OpKind::MatMul: return "matmul";
    case OpKind::Sum: return "sum";
    case OpKind::Mean: return "mean";
    case OpKind::Max: return "max";
    case OpKind::Softmax: return "softmax";
    case OpKind::LogSoftmax: return "log_softmax";
    case OpKind::Reshape: return "reshape";
    case OpKind::Transpose: return "transpose";
    case OpKind::Permute: return "permute";
    case OpKind::Expand: return "expand";
    case OpKind::FusedElementwise: return "fused_elementwise";
    case OpKind::FusedMatMul: return "fused_matmul";
  }
  return "unknown";
}

bool is_elementwise(OpKind op) { return op >= OpKind::Add && op <= OpKind::Gelu; }

Tensor evaluate(const Node& node, const std::vector<Tensor>& a) {
  switch (node.op) {
    case OpKind::Add: return ops::add(a[0], a[1]);
    case OpKind::Sub: return ops::sub(a[0], a[1]);
    case OpKind::Mul: return ops::mul(a[0], a[1]);
    case OpKind::Div: return ops::div(a[0], a[1]);
    case OpKind::Neg: return ops::mul(a[0], Tensor::full({}, -1.0));
    case OpKind::Exp: return ops::exp(a[0]);
    case OpKind::Log: return ops::log(a[0]);
    case OpKind::Tanh: return ops::tanh(a[0]);
    case OpKind::Relu: return ops::relu(a[0]);
    case OpKind::Silu: return ops::silu(a[0]);
    case OpKind::Gelu: return ops::gelu(a[0]);
    case OpKind::MatMul: return ops::matmul(a[0], a[1]);
    case OpKind::Sum: return ops::sum(a[0], node.ints, node.flag);
    case OpKind::Mean: return ops::mean(a[0], node.ints, node.flag);
    case OpKind::Max: return ops::max(a[0], node.ints, node.flag);
    case OpKind::Softmax: {
      autograd::NoGradGuard guard;
      return autograd::softmax(a[0], node.ints.at(0));
    }
    case OpKind::LogSoftmax: {
      autograd::NoGradGuard guard;
      return autograd::log_softmax(a[0], node.ints.at(0));
    }
    case OpKind::Reshape: return a[0].reshape(node.shape);
    case OpKind::Transpose: return a[0].transpose(node.ints.at(0), node.ints.at(1));
    case OpKind::Permute: return a[0].permute(node.ints);
    case OpKind::Expand: return a[0].expand(node.shape);
    case OpKind::FusedElementwise: return ops::fused_elementwise(node.program, a);
    case OpKind::FusedMatMul:
      return ops::matmul_bias_act(a[0], a[1], node.flag ? a[2] : Tensor(), static_cast<ops::Activation>(node.ints.at(0)));
    case OpKind::Input:
    case OpKind::Constant:
      break;
  }
  throw std::logic_error("evaluate called on a node without a computation");
}

std::vector<Tensor> Graph::run(const std::vector<Tensor>& args) const {
  if (args.size() != inputs.size()) throw std::invalid_argument("graph expects " + std::to_string(inputs.size()) + " inputs");
  const int count = static_cast<int>(nodes.size());

  std::vector<int> last_use(static_cast<std::size_t>(count), -1);
  for (int i = 0; i < count; ++i) {
    for (int in : nodes[static_cast<std::size_t>(i)].inputs) last_use[static_cast<std::size_t>(in)] = i;
  }
  for (int out : outputs) last_use[static_cast<std::size_t>(out)] = count;

  std::vector<Tensor> values(static_cast<std::size_t>(count));
  for (std::size_t k = 0; k < inputs.size(); ++k) {
    const Node& node = nodes[static_cast<std::size_t>(inputs[k])];
    if (args[k].shape() != node.shape || args[k].dtype() != node.dtype) {
      throw std::invalid_argument("input " + std::to_string(k) + " does not match the shape/dtype the graph was traced with");
    }
    values[static_cast<std::size_t>(inputs[k])] = args[k];
  }

  autograd::NoGradGuard no_grad;
  std::vector<Tensor> operands;
  for (int i = 0; i < count; ++i) {
    const Node& node = nodes[static_cast<std::size_t>(i)];
    if (node.op == OpKind::Constant) {
      values[static_cast<std::size_t>(i)] = node.constant;
    } else if (node.op != OpKind::Input) {
      operands.clear();
      for (int in : node.inputs) operands.push_back(values[static_cast<std::size_t>(in)]);
      values[static_cast<std::size_t>(i)] = evaluate(node, operands);
      operands.clear();
    }
    for (int in : node.inputs) {
      if (last_use[static_cast<std::size_t>(in)] == i) values[static_cast<std::size_t>(in)] = Tensor();
    }
  }

  std::vector<Tensor> result;
  for (int out : outputs) result.push_back(values[static_cast<std::size_t>(out)]);
  return result;
}

std::string Graph::dump() const {
  std::ostringstream os;
  const auto shape_str = [](const Shape& s) {
    std::string r = "[";
    for (std::size_t i = 0; i < s.size(); ++i) r += (i ? "," : "") + std::to_string(s[i]);
    return r + "]";
  };
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const Node& n = nodes[i];
    os << "%" << i << " = " << op_name(n.op);
    for (std::size_t k = 0; k < n.inputs.size(); ++k) os << (k ? ", %" : " %") << n.inputs[k];
    if (!n.ints.empty()) {
      os << " {";
      for (std::size_t k = 0; k < n.ints.size(); ++k) os << (k ? "," : "") << n.ints[k];
      os << "}";
    }
    if (n.op == OpKind::FusedElementwise) os << " <" << n.program.size() << " steps>";
    os << " : " << dtype_name(n.dtype) << shape_str(n.shape) << "\n";
  }
  os << "inputs:";
  for (int i : inputs) os << " %" << i;
  os << "\noutputs:";
  for (int o : outputs) os << " %" << o;
  os << "\n";
  return os.str();
}

std::map<std::string, int> Graph::op_counts() const {
  std::map<std::string, int> counts;
  for (const Node& n : nodes) ++counts[op_name(n.op)];
  return counts;
}

namespace {

// Rebuilds `graph` keeping nodes with remap[i] != kDrop. remap[i] must already
// point at the node's new index; callers fill it while emitting.
constexpr int kDrop = -1;

}  // namespace

void eliminate_dead_code(Graph& graph, PassStats& stats) {
  const std::size_t n = graph.nodes.size();
  std::vector<bool> live(n, false);
  for (int in : graph.inputs) live[static_cast<std::size_t>(in)] = true;
  for (int out : graph.outputs) live[static_cast<std::size_t>(out)] = true;
  for (std::size_t i = n; i-- > 0;) {
    if (!live[i]) continue;
    for (int in : graph.nodes[i].inputs) live[static_cast<std::size_t>(in)] = true;
  }
  std::vector<int> remap(n, kDrop);
  std::vector<Node> kept;
  for (std::size_t i = 0; i < n; ++i) {
    if (!live[i]) {
      ++stats.removed;
      continue;
    }
    Node node = std::move(graph.nodes[i]);
    for (int& in : node.inputs) in = remap[static_cast<std::size_t>(in)];
    remap[i] = static_cast<int>(kept.size());
    kept.push_back(std::move(node));
  }
  graph.nodes = std::move(kept);
  for (int& in : graph.inputs) in = remap[static_cast<std::size_t>(in)];
  for (int& out : graph.outputs) out = remap[static_cast<std::size_t>(out)];
}

void constant_fold(Graph& graph, PassStats& stats) {
  std::vector<Tensor> operands;
  for (Node& node : graph.nodes) {
    if (node.op == OpKind::Input || node.op == OpKind::Constant || node.inputs.empty()) continue;
    bool all_constant = true;
    for (int in : node.inputs) all_constant = all_constant && graph.nodes[static_cast<std::size_t>(in)].op == OpKind::Constant;
    if (!all_constant || node.op == OpKind::Expand) continue;  // keep broadcasts virtual

    operands.clear();
    for (int in : node.inputs) operands.push_back(graph.nodes[static_cast<std::size_t>(in)].constant);
    autograd::NoGradGuard no_grad;
    Tensor value = evaluate(node, operands);
    // Pre-materialize transposed weights so later GEMMs read them directly.
    if (node.op == OpKind::Transpose || node.op == OpKind::Permute) value = value.contiguous();
    node.op = OpKind::Constant;
    node.inputs.clear();
    node.ints.clear();
    node.constant = std::move(value);
    ++stats.folded;
  }
}

Tracer::~Tracer() {
  if (active_) stop();
}

void Tracer::start() {
  if (active_) throw std::logic_error("tracer is already active");
  active_ = true;
  previous_grad_ = autograd::grad_enabled();
  autograd::set_grad_enabled(false);
  autograd::set_trace_hook([this](const std::string& name, const std::vector<Tensor>& in, const Tensor& out,
                                  const autograd::TraceAttrs& attrs) { on_op(name, in, out, attrs); });
}

void Tracer::stop() {
  if (!active_) return;
  autograd::set_trace_hook({});
  autograd::set_grad_enabled(previous_grad_);
  active_ = false;
}

Tensor Tracer::input(const Tensor& tensor) {
  if (!ids_.contains(tensor.id())) {
    Node node;
    node.op = OpKind::Input;
    node.shape = tensor.shape();
    node.dtype = tensor.dtype();
    ids_[tensor.id()] = static_cast<int>(graph_.nodes.size());
    graph_.inputs.push_back(static_cast<int>(graph_.nodes.size()));
    graph_.nodes.push_back(std::move(node));
    keep_alive_.push_back(tensor);
  }
  return tensor;
}

void Tracer::output(const Tensor& tensor) { graph_.outputs.push_back(value_of(tensor)); }

int Tracer::value_of(const Tensor& tensor) {
  if (const auto it = ids_.find(tensor.id()); it != ids_.end()) return it->second;
  Node node;
  node.op = OpKind::Constant;
  node.shape = tensor.shape();
  node.dtype = tensor.dtype();
  node.constant = tensor.detach();
  const int index = static_cast<int>(graph_.nodes.size());
  ids_[tensor.id()] = index;
  graph_.nodes.push_back(std::move(node));
  keep_alive_.push_back(tensor);
  return index;
}

void Tracer::on_op(const std::string& name, const std::vector<Tensor>& inputs, const Tensor& out,
                   const autograd::TraceAttrs& attrs) {
  static const std::unordered_map<std::string, OpKind> kOps = {
      {"AddBackward", OpKind::Add},        {"SubBackward", OpKind::Sub},
      {"MulBackward", OpKind::Mul},        {"DivBackward", OpKind::Div},
      {"NegBackward", OpKind::Neg},        {"ExpBackward", OpKind::Exp},
      {"LogBackward", OpKind::Log},        {"TanhBackward", OpKind::Tanh},
      {"ReluBackward", OpKind::Relu},      {"SiluBackward", OpKind::Silu},
      {"GeluBackward", OpKind::Gelu},      {"MatmulBackward", OpKind::MatMul},
      {"SumBackward", OpKind::Sum},        {"MeanBackward", OpKind::Mean},
      {"MaxBackward", OpKind::Max},        {"SoftmaxBackward", OpKind::Softmax},
      {"LogSoftmaxBackward", OpKind::LogSoftmax}, {"ViewBackward", OpKind::Reshape},
      {"ReshapeBackward", OpKind::Reshape}, {"UnsqueezeBackward", OpKind::Reshape},
      {"SqueezeBackward", OpKind::Reshape}, {"TransposeBackward", OpKind::Transpose},
      {"PermuteBackward", OpKind::Permute}, {"ExpandBackward", OpKind::Expand},
  };
  if (name == "CloneBackward") {  // a copy never changes values: alias the result to its source
    ids_[out.id()] = value_of(inputs[0]);
    keep_alive_.push_back(out);
    return;
  }
  const auto it = kOps.find(name);
  if (it == kOps.end()) {
    throw std::runtime_error("operation '" + name.substr(0, name.size() - 8) + "' is not supported by the compiler");
  }
  Node node;
  node.op = it->second;
  for (const Tensor& t : inputs) node.inputs.push_back(value_of(t));
  node.shape = out.shape();
  node.dtype = out.dtype();
  node.ints = attrs.ints;
  node.flag = attrs.flag;
  ids_[out.id()] = static_cast<int>(graph_.nodes.size());
  graph_.nodes.push_back(std::move(node));
  keep_alive_.push_back(out);
}

}  // namespace tf::compiler
