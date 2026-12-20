#pragma once

#include "core/tensor.hpp"

namespace tf::ops {

struct LayerNormForward {
  Tensor out;
  Tensor xhat;  // normalized input, same shape as x
  Tensor rstd;  // 1 / sqrt(var + eps) per row, shape [rows]
};

// Normalizes over the last dimension; weight and bias have shape [D].
[[nodiscard]] LayerNormForward layer_norm_forward(const Tensor& x, const Tensor& weight, const Tensor& bias,
                                                  float eps);

struct LayerNormGrads {
  Tensor dx;
  Tensor dweight;
  Tensor dbias;
};

[[nodiscard]] LayerNormGrads layer_norm_backward(const Tensor& grad, const Tensor& xhat, const Tensor& rstd,
                                                 const Tensor& weight, bool need_dx, bool need_params);

}  // namespace tf::ops
