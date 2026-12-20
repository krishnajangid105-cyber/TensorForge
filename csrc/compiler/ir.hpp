#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "autograd/engine.hpp"
#include "core/tensor.hpp"
#include "ops/fused.hpp"

namespace tf::compiler {

enum class OpKind : std::uint8_t {
  Input,
  Constant,
  Add,
  Sub,
  Mul,
  Div,
  Neg,
  Exp,
  Log,
  Tanh,
  Relu,
  Silu,
  Gelu,
  MatMul,
  Sum,
  Mean,
  Max,
  Softmax,
  LogSoftmax,
  Reshape,
  Transpose,
  Permute,
  Expand,
  FusedElementwise,
  FusedMatMul,
};

[[nodiscard]] const char* op_name(OpKind op);
[[nodiscard]] bool is_elementwise(OpKind op);

// A graph vertex; it defines exactly one value, identified by its index in
// Graph::nodes. Nodes are stored in topological order.
struct Node {
  OpKind op = OpKind::Input;
  std::vector<int> inputs;
  Shape shape;
  DType dtype = DType::Float32;
  std::vector<std::int64_t> ints;    // reduction axes, permutation, dims, or activation code
  bool flag = false;                 // keepdim (reductions) / has_bias (FusedMatMul)
  Tensor constant;                   // payload of Constant nodes
  std::vector<ops::EwStep> program;  // payload of FusedElementwise nodes
};

class Graph {
 public:
  std::vector<Node> nodes;
  std::vector<int> inputs;
  std::vector<int> outputs;

  // Executes the graph. Intermediates are released right after their last use.
  [[nodiscard]] std::vector<Tensor> run(const std::vector<Tensor>& args) const;
  [[nodiscard]] std::string dump() const;
  [[nodiscard]] std::map<std::string, int> op_counts() const;
};

// Computes one node from its already evaluated operands (never Input/Constant).
[[nodiscard]] Tensor evaluate(const Node& node, const std::vector<Tensor>& args);

struct PassStats {
  int simplified = 0;           // identity views removed or collapsed
  int folded = 0;               // nodes replaced by precomputed constants
  int removed = 0;              // dead nodes dropped
  int fused_matmul = 0;         // MatMul(+Bias)(+Activation) chains fused
  int fused_elementwise = 0;    // elementwise groups fused into one loop
  int elementwise_absorbed = 0; // elementwise nodes folded into those groups
};

void simplify(Graph& graph, PassStats& stats);
void constant_fold(Graph& graph, PassStats& stats);
void eliminate_dead_code(Graph& graph, PassStats& stats);
void fuse_matmul_bias_act(Graph& graph, PassStats& stats);
void fuse_elementwise(Graph& graph, PassStats& stats);

// simplify -> constant fold -> DCE -> matmul fusion -> elementwise fusion -> DCE.
PassStats optimize(Graph& graph);

// Records every op executed between start() and stop() (grad mode is off while
// active). Tensors that were neither registered as inputs nor produced during
// the trace become constants.
class Tracer {
 public:
  Tracer() = default;
  ~Tracer();
  Tracer(const Tracer&) = delete;
  Tracer& operator=(const Tracer&) = delete;

  void start();
  void stop();
  Tensor input(const Tensor& tensor);
  void output(const Tensor& tensor);
  [[nodiscard]] Graph graph() const { return graph_; }

 private:
  int value_of(const Tensor& tensor);
  void on_op(const std::string& name, const std::vector<Tensor>& inputs, const Tensor& out,
             const autograd::TraceAttrs& attrs);

  Graph graph_;
  std::map<const void*, int> ids_;
  std::vector<Tensor> keep_alive_;
  bool active_ = false;
  bool previous_grad_ = true;
};

}  // namespace tf::compiler
