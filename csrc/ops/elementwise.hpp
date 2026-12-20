#pragma once

#include <cstdint>
#include <vector>

#include "core/tensor.hpp"

namespace tf::ops {

// Binary ops broadcast NumPy-style over arbitrarily strided float32 inputs and
// always return a fresh contiguous tensor.
[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor sub(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor mul(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor div(const Tensor& a, const Tensor& b);

[[nodiscard]] Tensor exp(const Tensor& x);
[[nodiscard]] Tensor log(const Tensor& x);
[[nodiscard]] Tensor tanh(const Tensor& x);
[[nodiscard]] Tensor relu(const Tensor& x);
[[nodiscard]] Tensor silu(const Tensor& x);
// Exact erf-based GELU (matches torch.nn.functional.gelu default).
[[nodiscard]] Tensor gelu(const Tensor& x);

// 1.0f where a == b (after broadcasting), else 0.0f.
[[nodiscard]] Tensor eq(const Tensor& a, const Tensor& b);

// Gradient kernels: each returns grad_out * d(activation)/d(input), where the
// second argument is the activation input (or output for tanh).
[[nodiscard]] Tensor relu_backward(const Tensor& grad, const Tensor& x);
[[nodiscard]] Tensor tanh_backward(const Tensor& grad, const Tensor& y);
[[nodiscard]] Tensor silu_backward(const Tensor& grad, const Tensor& x);
[[nodiscard]] Tensor gelu_backward(const Tensor& grad, const Tensor& x);

// Writes src (broadcast to dst's shape) into the possibly strided view dst.
void copy_(const Tensor& dst, const Tensor& src);

// Axis reductions. An empty `dims` reduces over every axis; negative axes are
// allowed. `max` rejects empty reductions.
[[nodiscard]] Tensor sum(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);
[[nodiscard]] Tensor mean(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);
[[nodiscard]] Tensor max(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);

}  // namespace tf::ops
