#pragma once

#include <cstdint>
#include <optional>

#include "core/tensor.hpp"

namespace tf::ops {

struct Quantized {
  Tensor values;  // int8 in [-127, 127]
  Tensor scales;  // float32: [1] for per-tensor, [C] for per-channel
};

// Symmetric quantization: scale = max(|x|) / 127, q = clamp(round(x / scale)).
// An all-zero input gets scale 1 so that dequantization stays finite.
[[nodiscard]] Quantized quantize_per_tensor(const Tensor& x);
[[nodiscard]] Quantized quantize_per_channel(const Tensor& x, std::int64_t axis);
[[nodiscard]] Tensor dequantize(const Tensor& q, const Tensor& scales, std::optional<std::int64_t> axis);

// int32 result of a [M, K] int8 matrix times the transpose of a [N, K] int8
// matrix (so both operands are read along contiguous rows). K is limited so the
// int32 accumulators cannot overflow.
[[nodiscard]] Tensor int8_matmul_i32(const Tensor& a, const Tensor& b_t);

// float32 [M, N] = a_scale * b_scale[n] * (a @ b_t^T) + bias[n], with int32
// accumulation. b_scale has one entry (per-tensor) or N (per-channel); bias may
// be undefined.
[[nodiscard]] Tensor qmatmul(const Tensor& a, float a_scale, const Tensor& b_t, const Tensor& b_scale,
                             const Tensor& bias);

// y = x @ W^T + bias for float32 x [..., K] and pre-quantized weights wq [N, K]:
// activations are quantized dynamically (per-tensor) on every call.
[[nodiscard]] Tensor quantized_linear(const Tensor& x, const Tensor& wq, const Tensor& w_scale, const Tensor& bias);

}  // namespace tf::ops
