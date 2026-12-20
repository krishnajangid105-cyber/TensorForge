#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/tensor.hpp"

namespace tf::autograd {

[[nodiscard]] bool grad_enabled();
void set_grad_enabled(bool enabled);

class NoGradGuard {
 public:
  NoGradGuard() : previous_(grad_enabled()) { set_grad_enabled(false); }
  ~NoGradGuard() { set_grad_enabled(previous_); }
  NoGradGuard(const NoGradGuard&) = delete;
  NoGradGuard& operator=(const NoGradGuard&) = delete;

 private:
  bool previous_;
};

class Node;

// Extra operator parameters (reduction axes, permutations, ...) reported to a
// trace hook, which sees every op through record().
struct TraceAttrs {
  std::vector<std::int64_t> ints;
  bool flag = false;
};

using TraceHook = std::function<void(const std::string& name, const std::vector<Tensor>& inputs, const Tensor& out,
                                     const TraceAttrs& attrs)>;

// Installs (or, with an empty function, removes) the calling thread's hook.
void set_trace_hook(TraceHook hook);

// Link from a node to the producer of one of its inputs. A null node means the
// input does not require gradients.
struct Edge {
  std::shared_ptr<Node> node;
};

// A vertex of the dynamic graph. Every op has exactly one output, so a node
// receives one gradient and returns one gradient per input (undefined for
// inputs that need none).
class Node {
 public:
  explicit Node(std::string name) : name_(std::move(name)) {}
  virtual ~Node() = default;
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;

  virtual std::vector<Tensor> apply(const Tensor& grad_output) = 0;
  virtual void release() {}

  [[nodiscard]] const std::string& name() const noexcept { return name_; }

  std::vector<Edge> next_edges;

 private:
  std::string name_;
};

using BackwardFn = std::function<std::vector<Tensor>(const Tensor& grad, const std::vector<Tensor>& saved,
                                                     const std::vector<bool>& needs_grad)>;

// Tensors needed by the backward closure live in saved_tensors (not in the
// closure) so release() can free them after backward. Saved outputs must be
// detached aliases to avoid a reference cycle through the output's grad_fn.
class FunctionNode final : public Node {
 public:
  FunctionNode(std::string name, std::vector<Tensor> saved, BackwardFn fn)
      : Node(std::move(name)), saved_tensors(std::move(saved)), fn_(std::move(fn)) {}

  std::vector<Tensor> apply(const Tensor& grad_output) override;
  void release() override;

  std::vector<Tensor> saved_tensors;

 private:
  BackwardFn fn_;
  bool released_ = false;
};

class AccumulateGrad final : public Node {
 public:
  explicit AccumulateGrad(Tensor variable) : Node("AccumulateGrad"), variable_(std::move(variable)) {}
  std::vector<Tensor> apply(const Tensor& grad_output) override;

 private:
  Tensor variable_;
};

[[nodiscard]] Edge gradient_edge(const Tensor& tensor);

// Attaches a FunctionNode to `out` when grad mode is on and any input requires
// grad; otherwise returns `out` untouched.
Tensor record(Tensor out, std::string name, const std::vector<Tensor>& inputs, std::vector<Tensor> saved,
              BackwardFn fn, TraceAttrs attrs = {});

// Reverse-mode sweep in topological order. Frees saved tensors unless
// retain_graph is set. An undefined `grad` defaults to ones for scalar roots.
void backward(const Tensor& root, Tensor grad = {}, bool retain_graph = false);

}  // namespace tf::autograd
