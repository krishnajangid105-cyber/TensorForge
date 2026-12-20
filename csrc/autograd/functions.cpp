#include "autograd/functions.hpp"

#include <stdexcept>

#include "ops/conv2d.hpp"
#include "ops/elementwise.hpp"
#include "ops/index.hpp"
#include "ops/normalization.hpp"

namespace tf::autograd {

namespace {

Tensor scalar(double value) { return Tensor::full({}, value); }

std::int64_t normalize(std::int64_t dim, std::int64_t ndim) {
  if (dim < -ndim || dim >= ndim) throw std::out_of_range("dimension out of range");
  return dim < 0 ? dim + ndim : dim;
}

// Sums a broadcast gradient back down to the shape of the original operand.
Tensor reduce_to(const Tensor& grad, const Shape& shape) {
  if (grad.shape() == shape) return grad;
  const std::size_t lead = grad.shape().size() - shape.size();
  std::vector<std::int64_t> dims;
  for (std::size_t i = 0; i < grad.shape().size(); ++i) {
    if (i < lead || (shape[i - lead] == 1 && grad.shape()[i] != 1)) dims.push_back(static_cast<std::int64_t>(i));
  }
  return ops::sum(grad, dims, true).reshape(shape);
}

Shape keep_shape(const Shape& shape, const std::vector<std::int64_t>& dims) {
  Shape keep = shape;
  const auto nd = static_cast<std::int64_t>(shape.size());
  if (dims.empty()) {
    keep.assign(shape.size(), 1);
  } else {
    for (std::int64_t d : dims) keep[static_cast<std::size_t>(normalize(d, nd))] = 1;
  }
  return keep;
}

std::int64_t reduced_count(const Shape& shape, const Shape& keep) {
  std::int64_t count = 1;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (keep[i] == 1) count *= shape[i];
  }
  return count;
}

// Backward of a pure view op: the gradient is mapped through `to_input`.
Tensor view_op(const Tensor& x, Tensor out, const char* name, std::function<Tensor(const Tensor&)> to_input,
               TraceAttrs attrs = {}) {
  return record(std::move(out), name, {x}, {},
                [to_input = std::move(to_input)](const Tensor& g, const std::vector<Tensor>&,
                                                 const std::vector<bool>&) -> std::vector<Tensor> {
                  return {to_input(g)};
                },
                std::move(attrs));
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  return record(ops::add(a, b), "AddBackward", {a, b}, {},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, const std::vector<Tensor>&,
                                                 const std::vector<bool>& needs) {
                  return std::vector<Tensor>{needs[0] ? reduce_to(g, sa) : Tensor(),
                                             needs[1] ? reduce_to(g, sb) : Tensor()};
                });
}

Tensor sub(const Tensor& a, const Tensor& b) {
  return record(ops::sub(a, b), "SubBackward", {a, b}, {},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, const std::vector<Tensor>&,
                                                 const std::vector<bool>& needs) {
                  return std::vector<Tensor>{needs[0] ? reduce_to(g, sa) : Tensor(),
                                             needs[1] ? reduce_to(ops::mul(g, scalar(-1.0)), sb) : Tensor()};
                });
}

Tensor mul(const Tensor& a, const Tensor& b) {
  return record(ops::mul(a, b), "MulBackward", {a, b}, {a, b},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, const std::vector<Tensor>& saved,
                                                 const std::vector<bool>& needs) {
                  return std::vector<Tensor>{needs[0] ? reduce_to(ops::mul(g, saved[1]), sa) : Tensor(),
                                             needs[1] ? reduce_to(ops::mul(g, saved[0]), sb) : Tensor()};
                });
}

Tensor div(const Tensor& a, const Tensor& b) {
  return record(ops::div(a, b), "DivBackward", {a, b}, {a, b},
                [sa = a.shape(), sb = b.shape()](const Tensor& g, const std::vector<Tensor>& saved,
                                                 const std::vector<bool>& needs) {
                  Tensor ga;
                  Tensor gb;
                  if (needs[0]) ga = reduce_to(ops::div(g, saved[1]), sa);
                  if (needs[1]) {
                    const Tensor num = ops::mul(ops::mul(g, saved[0]), scalar(-1.0));
                    gb = reduce_to(ops::div(num, ops::mul(saved[1], saved[1])), sb);
                  }
                  return std::vector<Tensor>{ga, gb};
                });
}

Tensor neg(const Tensor& x) {
  return record(ops::mul(x, scalar(-1.0)), "NegBackward", {x}, {},
                [](const Tensor& g, const std::vector<Tensor>&, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::mul(g, scalar(-1.0))};
                });
}

Tensor exp(const Tensor& x) {
  Tensor out = ops::exp(x);
  return record(out, "ExpBackward", {x}, {out.detach()},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::mul(g, saved[0])};
                });
}

Tensor log(const Tensor& x) {
  return record(ops::log(x), "LogBackward", {x}, {x},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::div(g, saved[0])};
                });
}

Tensor tanh(const Tensor& x) {
  Tensor out = ops::tanh(x);
  return record(out, "TanhBackward", {x}, {out.detach()},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::tanh_backward(g, saved[0])};
                });
}

Tensor relu(const Tensor& x) {
  return record(ops::relu(x), "ReluBackward", {x}, {x},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::relu_backward(g, saved[0])};
                });
}

Tensor silu(const Tensor& x) {
  return record(ops::silu(x), "SiluBackward", {x}, {x},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::silu_backward(g, saved[0])};
                });
}

Tensor gelu(const Tensor& x) {
  return record(ops::gelu(x), "GeluBackward", {x}, {x},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::gelu_backward(g, saved[0])};
                });
}

Tensor sum(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  return record(ops::sum(x, dims, keepdim), "SumBackward", {x}, {},
                [shape = x.shape(), keep = keep_shape(x.shape(), dims)](
                    const Tensor& g, const std::vector<Tensor>&, const std::vector<bool>&) {
                  return std::vector<Tensor>{g.reshape(keep).expand(shape)};
                },
                TraceAttrs{dims, keepdim});
}

Tensor mean(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  const Shape keep = keep_shape(x.shape(), dims);
  const double inv = 1.0 / static_cast<double>(reduced_count(x.shape(), keep));
  return record(ops::mean(x, dims, keepdim), "MeanBackward", {x}, {},
                [shape = x.shape(), keep, inv](const Tensor& g, const std::vector<Tensor>&,
                                               const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::mul(g.reshape(keep), scalar(inv)).expand(shape)};
                },
                TraceAttrs{dims, keepdim});
}

Tensor max(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  Tensor out = ops::max(x, dims, keepdim);
  return record(out, "MaxBackward", {x}, {x, out.detach()},
                [dims, keep = keep_shape(x.shape(), dims)](const Tensor& g, const std::vector<Tensor>& saved,
                                                            const std::vector<bool>&) {
                  const Tensor mask = ops::eq(saved[0], saved[1].reshape(keep));
                  const Tensor ties = ops::sum(mask, dims, true);
                  return std::vector<Tensor>{ops::mul(ops::div(mask, ties), g.reshape(keep))};
                },
                TraceAttrs{dims, keepdim});
}

Tensor matmul(const Tensor& a, const Tensor& b, ops::GemmBackend backend) {
  return record(ops::matmul(a, b, backend), "MatmulBackward", {a, b}, {a, b},
                [sa = a.shape(), sb = b.shape(), backend](const Tensor& g, const std::vector<Tensor>& saved,
                                                          const std::vector<bool>& needs) {
                  Tensor ga;
                  Tensor gb;
                  if (needs[0]) ga = reduce_to(ops::matmul(g, saved[1].transpose(-1, -2), backend), sa);
                  if (needs[1]) gb = reduce_to(ops::matmul(saved[0].transpose(-1, -2), g, backend), sb);
                  return std::vector<Tensor>{ga, gb};
                });
}

Tensor transpose(const Tensor& x, std::int64_t dim0, std::int64_t dim1) {
  return view_op(x, x.transpose(dim0, dim1), "TransposeBackward",
                 [dim0, dim1](const Tensor& g) { return g.transpose(dim0, dim1); }, TraceAttrs{{dim0, dim1}, false});
}

Tensor permute(const Tensor& x, const std::vector<std::int64_t>& dims) {
  std::vector<std::int64_t> inverse(dims.size());
  for (std::size_t i = 0; i < dims.size(); ++i) {
    inverse[static_cast<std::size_t>(normalize(dims[i], x.ndim()))] = static_cast<std::int64_t>(i);
  }
  return view_op(x, x.permute(dims), "PermuteBackward",
                 [inverse](const Tensor& g) { return g.permute(inverse); }, TraceAttrs{dims, false});
}

Tensor view(const Tensor& x, Shape shape) {
  return view_op(x, x.view(std::move(shape)), "ViewBackward",
                 [in = x.shape()](const Tensor& g) { return g.reshape(in); });
}

Tensor reshape(const Tensor& x, Shape shape) {
  return view_op(x, x.reshape(std::move(shape)), "ReshapeBackward",
                 [in = x.shape()](const Tensor& g) { return g.reshape(in); });
}

Tensor unsqueeze(const Tensor& x, std::int64_t dim) {
  return view_op(x, x.unsqueeze(dim), "UnsqueezeBackward",
                 [in = x.shape()](const Tensor& g) { return g.reshape(in); });
}

Tensor squeeze(const Tensor& x, std::optional<std::int64_t> dim) {
  return view_op(x, x.squeeze(dim), "SqueezeBackward", [in = x.shape()](const Tensor& g) { return g.reshape(in); });
}

Tensor expand(const Tensor& x, const Shape& shape) {
  return view_op(x, x.expand(shape), "ExpandBackward",
                 [in = x.shape()](const Tensor& g) { return reduce_to(g, in); });
}

Tensor select(const Tensor& x, std::int64_t dim, std::int64_t index) {
  return view_op(x, x.select(dim, index), "SelectBackward", [in = x.shape(), dim, index](const Tensor& g) {
    Tensor zeros = Tensor::zeros(in);
    ops::copy_(zeros.select(dim, index), g);
    return zeros;
  });
}

Tensor slice(const Tensor& x, std::int64_t dim, std::optional<std::int64_t> start,
             std::optional<std::int64_t> stop, std::int64_t step) {
  return view_op(x, x.slice(dim, start, stop, step), "SliceBackward",
                 [in = x.shape(), dim, start, stop, step](const Tensor& g) {
                   Tensor zeros = Tensor::zeros(in);
                   ops::copy_(zeros.slice(dim, start, stop, step), g);
                   return zeros;
                 });
}

Tensor contiguous(const Tensor& x) {
  if (x.is_contiguous()) return x;
  return clone(x);
}

Tensor clone(const Tensor& x) {
  return view_op(x, x.clone(), "CloneBackward", [](const Tensor& g) { return g; });
}

Tensor softmax(const Tensor& x, std::int64_t dim) {
  const std::vector<std::int64_t> dims{dim};
  const Tensor shifted = ops::sub(x, ops::max(x, dims, true));
  const Tensor e = ops::exp(shifted);
  Tensor out = ops::div(e, ops::sum(e, dims, true));
  return record(out, "SoftmaxBackward", {x}, {out.detach()},
                [dims](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  const Tensor dot = ops::sum(ops::mul(g, saved[0]), dims, true);
                  return std::vector<Tensor>{ops::mul(saved[0], ops::sub(g, dot))};
                },
                TraceAttrs{{dim}, false});
}

Tensor log_softmax(const Tensor& x, std::int64_t dim) {
  const std::vector<std::int64_t> dims{dim};
  const Tensor shifted = ops::sub(x, ops::max(x, dims, true));
  Tensor out = ops::sub(shifted, ops::log(ops::sum(ops::exp(shifted), dims, true)));
  return record(out, "LogSoftmaxBackward", {x}, {out.detach()},
                [dims](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  const Tensor total = ops::sum(g, dims, true);
                  return std::vector<Tensor>{ops::sub(g, ops::mul(ops::exp(saved[0]), total))};
                },
                TraceAttrs{{dim}, false});
}

Tensor cross_entropy(const Tensor& logits, const Tensor& targets) {
  if (logits.ndim() != 2 || logits.dtype() != DType::Float32) {
    throw std::invalid_argument("cross_entropy expects float32 logits of shape [N, C]");
  }
  if (targets.ndim() != 1 || targets.dtype() != DType::Int32 || targets.size(0) != logits.size(0)) {
    throw std::invalid_argument("cross_entropy expects int32 targets of shape [N]");
  }
  const std::int64_t n = logits.size(0);
  const std::int64_t c = logits.size(1);
  const Tensor shifted = ops::sub(logits, ops::max(logits, {1}, true));
  const Tensor log_probs = ops::sub(shifted, ops::log(ops::sum(ops::exp(shifted), {1}, true)));
  const Tensor labels = targets.contiguous();

  const float* lp = log_probs.data<float>();
  const std::int32_t* t = labels.data<std::int32_t>();
  double total = 0.0;
  for (std::int64_t i = 0; i < n; ++i) {
    if (t[i] < 0 || t[i] >= c) throw std::out_of_range("target class index out of range");
    total -= lp[i * c + t[i]];
  }
  return record(Tensor::full({}, total / static_cast<double>(n)), "CrossEntropyBackward", {logits},
                {ops::exp(log_probs), labels},
                [n, c](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  Tensor grad = saved[0].clone();
                  float* p = grad.data<float>();
                  const std::int32_t* labels = saved[1].data<std::int32_t>();
                  for (std::int64_t i = 0; i < n; ++i) p[i * c + labels[i]] -= 1.0f;
                  return std::vector<Tensor>{ops::mul(grad, ops::div(g, scalar(static_cast<double>(n))))};
                });
}

Tensor conv2d(const Tensor& x, const Tensor& weight, std::int64_t stride, std::int64_t padding) {
  return record(ops::conv2d(x, weight, stride, padding), "Conv2DBackward", {x, weight}, {x, weight},
                [xs = x.shape(), ws = weight.shape(), stride, padding](const Tensor& g, const std::vector<Tensor>& saved,
                                                                      const std::vector<bool>& needs) {
                  Tensor gx;
                  Tensor gw;
                  if (needs[0]) gx = ops::conv2d_backward_input(g, saved[1], xs, stride, padding);
                  if (needs[1]) gw = ops::conv2d_backward_weight(g, saved[0], ws, stride, padding);
                  return std::vector<Tensor>{gx, gw};
                });
}

Tensor max_pool2d(const Tensor& x, std::int64_t kernel_size, std::int64_t stride) {
  ops::PoolResult pooled = ops::max_pool2d(x, kernel_size, stride == 0 ? kernel_size : stride);
  return record(pooled.out, "MaxPool2DBackward", {x}, {pooled.indices},
                [xs = x.shape()](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::max_pool2d_backward(g, saved[0], xs)};
                });
}

Tensor embedding(const Tensor& weight, const Tensor& indices) {
  if (weight.ndim() != 2 || weight.dtype() != DType::Float32) {
    throw std::invalid_argument("embedding weight must be a float32 matrix [V, D]");
  }
  if (indices.dtype() != DType::Int32) throw std::invalid_argument("embedding indices must be int32");
  const Tensor flat = indices.reshape({-1});
  Shape out_shape = indices.shape();
  out_shape.push_back(weight.size(1));
  Tensor out = ops::index_select(weight, flat).view(out_shape);
  return record(out, "EmbeddingBackward", {weight}, {flat.contiguous()},
                [rows = weight.size(0), dim = weight.size(1)](const Tensor& g, const std::vector<Tensor>& saved,
                                                              const std::vector<bool>&) {
                  return std::vector<Tensor>{ops::scatter_add_rows(g.reshape({-1, dim}), saved[0], rows)};
                });
}

Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, double eps) {
  ops::LayerNormForward fwd = ops::layer_norm_forward(x, weight, bias, static_cast<float>(eps));
  return record(fwd.out, "LayerNormBackward", {x, weight, bias}, {fwd.xhat, fwd.rstd, weight},
                [](const Tensor& g, const std::vector<Tensor>& saved, const std::vector<bool>& needs) {
                  const ops::LayerNormGrads grads =
                      ops::layer_norm_backward(g, saved[0], saved[1], saved[2], needs[0], needs[1] || needs[2]);
                  return std::vector<Tensor>{grads.dx, needs[1] ? grads.dweight : Tensor(),
                                             needs[2] ? grads.dbias : Tensor()};
                });
}

}  // namespace tf::autograd
