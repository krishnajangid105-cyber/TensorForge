#include "autograd/engine.hpp"

#include <deque>
#include <stdexcept>
#include <unordered_map>

#include "ops/elementwise.hpp"

namespace tf::autograd {

namespace {
thread_local bool g_grad_enabled = true;
thread_local TraceHook g_trace_hook;
}

bool grad_enabled() { return g_grad_enabled; }
void set_grad_enabled(bool enabled) { g_grad_enabled = enabled; }
void set_trace_hook(TraceHook hook) { g_trace_hook = std::move(hook); }

std::vector<Tensor> FunctionNode::apply(const Tensor& grad_output) {
  if (released_) {
    throw std::runtime_error(
        "trying to backward through the graph a second time; pass retain_graph=True on the first call");
  }
  std::vector<bool> needs(next_edges.size());
  for (std::size_t i = 0; i < next_edges.size(); ++i) needs[i] = next_edges[i].node != nullptr;
  return fn_(grad_output, saved_tensors, needs);
}

void FunctionNode::release() {
  saved_tensors.clear();
  released_ = true;
}

std::vector<Tensor> AccumulateGrad::apply(const Tensor& grad_output) {
  if (grad_output.shape() != variable_.shape()) {
    throw std::runtime_error("gradient shape does not match the shape of the leaf tensor");
  }
  const Tensor current = variable_.grad();
  variable_.set_grad(current.defined() ? ops::add(current, grad_output) : grad_output.clone());
  return {};
}

Edge gradient_edge(const Tensor& tensor) {
  if (!tensor.requires_grad()) return {};
  if (const auto& fn = tensor.grad_fn()) return {fn};
  std::shared_ptr<Node> accumulator = tensor.grad_accumulator();
  if (!accumulator) {
    accumulator = std::make_shared<AccumulateGrad>(tensor);
    tensor.set_grad_accumulator(accumulator);
  }
  return {accumulator};
}

Tensor record(Tensor out, std::string name, const std::vector<Tensor>& inputs, std::vector<Tensor> saved,
              BackwardFn fn, TraceAttrs attrs) {
  if (g_trace_hook) g_trace_hook(name, inputs, out, attrs);
  if (!grad_enabled()) return out;
  bool any = false;
  for (const Tensor& input : inputs) any = any || input.requires_grad();
  if (!any) return out;
  auto node = std::make_shared<FunctionNode>(std::move(name), std::move(saved), std::move(fn));
  for (const Tensor& input : inputs) node->next_edges.push_back(gradient_edge(input));
  out.set_grad_fn(std::move(node));
  return out;
}

void backward(const Tensor& root, Tensor grad, bool retain_graph) {
  if (!root.requires_grad()) throw std::runtime_error("tensor does not require grad and has no grad_fn");
  if (!grad.defined()) {
    if (root.numel() != 1) throw std::runtime_error("grad can be implicitly created only for scalar outputs");
    grad = Tensor::full(root.shape(), 1.0);
  } else if (grad.shape() != root.shape()) {
    throw std::runtime_error("gradient shape does not match the tensor it is propagated from");
  }

  const Edge root_edge = gradient_edge(root);

  // Kahn's algorithm: count incoming edges, then run a node only once every
  // consumer has contributed its gradient.
  std::unordered_map<Node*, int> pending;
  std::vector<Node*> stack{root_edge.node.get()};
  std::unordered_map<Node*, bool> seen{{root_edge.node.get(), true}};
  while (!stack.empty()) {
    Node* node = stack.back();
    stack.pop_back();
    for (const Edge& edge : node->next_edges) {
      if (!edge.node) continue;
      ++pending[edge.node.get()];
      if (seen.emplace(edge.node.get(), true).second) stack.push_back(edge.node.get());
    }
  }

  std::unordered_map<Node*, Tensor> buffers;
  std::unordered_map<Node*, std::shared_ptr<Node>> owners{{root_edge.node.get(), root_edge.node}};
  buffers[root_edge.node.get()] = std::move(grad);
  std::deque<Node*> ready{root_edge.node.get()};

  while (!ready.empty()) {
    Node* node = ready.front();
    ready.pop_front();
    const std::shared_ptr<Node> keep_alive = owners.at(node);

    std::vector<Tensor> input_grads(node->next_edges.size());
    if (auto it = buffers.find(node); it != buffers.end() && it->second.defined()) {
      input_grads = node->apply(it->second);
      if (!retain_graph) node->release();
      input_grads.resize(node->next_edges.size());
    }
    buffers.erase(node);

    for (std::size_t i = 0; i < node->next_edges.size(); ++i) {
      const Edge& edge = node->next_edges[i];
      if (!edge.node) continue;
      Node* next = edge.node.get();
      owners.emplace(next, edge.node);
      if (input_grads[i].defined()) {
        Tensor& slot = buffers[next];
        slot = slot.defined() ? ops::add(slot, input_grads[i]) : input_grads[i];
      }
      if (--pending[next] == 0) ready.push_back(next);
    }
  }
}

}  // namespace tf::autograd
