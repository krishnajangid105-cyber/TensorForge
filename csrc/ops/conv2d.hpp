#pragma once

#include <cstdint>

#include "core/tensor.hpp"

namespace tf::ops {

struct ConvGeometry {
  std::int64_t n, c, h, w;   // input  [N, C, H, W]
  std::int64_t o, kh, kw;    // weight [O, C, KH, KW]
  std::int64_t stride, pad;  // symmetric zero padding
  std::int64_t oh, ow;       // output spatial size

  [[nodiscard]] std::int64_t patch() const noexcept { return c * kh * kw; }
  [[nodiscard]] std::int64_t out_area() const noexcept { return oh * ow; }
};

[[nodiscard]] ConvGeometry conv_geometry(const Shape& input, const Shape& weight, std::int64_t stride,
                                         std::int64_t pad);

// Unfolds one [C, H, W] image into a [C*KH*KW, OH*OW] row-major matrix.
void im2col(const float* image, const ConvGeometry& g, float* cols);
// Adjoint of im2col: accumulates columns back into a [C, H, W] image (which
// the caller must have zeroed).
void col2im(const float* cols, const ConvGeometry& g, float* image);

// out[n] = W[O, C*KH*KW] * im2col(x[n]), computed with the GEMM kernel.
[[nodiscard]] Tensor conv2d(const Tensor& x, const Tensor& weight, std::int64_t stride, std::int64_t pad);
[[nodiscard]] Tensor conv2d_backward_input(const Tensor& grad, const Tensor& weight, const Shape& input_shape,
                                           std::int64_t stride, std::int64_t pad);
[[nodiscard]] Tensor conv2d_backward_weight(const Tensor& grad, const Tensor& x, const Shape& weight_shape,
                                            std::int64_t stride, std::int64_t pad);

struct PoolResult {
  Tensor out;
  Tensor indices;  // int32, flat offset of each maximum within its [H, W] plane
};

// Max pooling with a square window and no padding. Ties pick the first element.
[[nodiscard]] PoolResult max_pool2d(const Tensor& x, std::int64_t kernel, std::int64_t stride);
[[nodiscard]] Tensor max_pool2d_backward(const Tensor& grad, const Tensor& indices, const Shape& input_shape);

}  // namespace tf::ops
