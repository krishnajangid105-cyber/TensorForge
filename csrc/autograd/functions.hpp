#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "autograd/engine.hpp"
#include "ops/gemm.hpp"

namespace tf::autograd {

// Differentiable counterparts of the kernels in ops/. Each runs the raw kernel
// and, when grad mode is on and an input requires grad, records a node.

[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor sub(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor mul(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor div(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor neg(const Tensor& x);

[[nodiscard]] Tensor exp(const Tensor& x);
[[nodiscard]] Tensor log(const Tensor& x);
[[nodiscard]] Tensor tanh(const Tensor& x);
[[nodiscard]] Tensor relu(const Tensor& x);
[[nodiscard]] Tensor silu(const Tensor& x);
[[nodiscard]] Tensor gelu(const Tensor& x);

[[nodiscard]] Tensor sum(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);
[[nodiscard]] Tensor mean(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);
// Gradient is split evenly among tied maxima.
[[nodiscard]] Tensor max(const Tensor& x, const std::vector<std::int64_t>& dims = {}, bool keepdim = false);

[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b,
                            ops::GemmBackend backend = ops::GemmBackend::SimdOmp);

[[nodiscard]] Tensor transpose(const Tensor& x, std::int64_t dim0, std::int64_t dim1);
[[nodiscard]] Tensor permute(const Tensor& x, const std::vector<std::int64_t>& dims);
[[nodiscard]] Tensor view(const Tensor& x, Shape shape);
[[nodiscard]] Tensor reshape(const Tensor& x, Shape shape);
[[nodiscard]] Tensor unsqueeze(const Tensor& x, std::int64_t dim);
[[nodiscard]] Tensor squeeze(const Tensor& x, std::optional<std::int64_t> dim = std::nullopt);
[[nodiscard]] Tensor expand(const Tensor& x, const Shape& shape);
[[nodiscard]] Tensor select(const Tensor& x, std::int64_t dim, std::int64_t index);
[[nodiscard]] Tensor slice(const Tensor& x, std::int64_t dim, std::optional<std::int64_t> start,
                           std::optional<std::int64_t> stop, std::int64_t step = 1);
[[nodiscard]] Tensor contiguous(const Tensor& x);
[[nodiscard]] Tensor clone(const Tensor& x);

[[nodiscard]] Tensor softmax(const Tensor& x, std::int64_t dim);
[[nodiscard]] Tensor log_softmax(const Tensor& x, std::int64_t dim);
// Mean negative log-likelihood of int32 class indices `targets` [N] under
// logits [N, C], computed with a max-shifted log-sum-exp.
[[nodiscard]] Tensor cross_entropy(const Tensor& logits, const Tensor& targets);

// Square-window max pooling; stride 0 means "same as kernel_size".
[[nodiscard]] Tensor max_pool2d(const Tensor& x, std::int64_t kernel_size, std::int64_t stride = 0);
[[nodiscard]] Tensor conv2d(const Tensor& x, const Tensor& weight, std::int64_t stride = 1, std::int64_t padding = 0);
// Row lookup: weight [V, D], int32 indices of any shape -> [*indices.shape, D].
[[nodiscard]] Tensor embedding(const Tensor& weight, const Tensor& indices);
// Normalizes over the last dimension with learnable scale and shift.
[[nodiscard]] Tensor layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, double eps = 1e-5);

}  // namespace tf::autograd
