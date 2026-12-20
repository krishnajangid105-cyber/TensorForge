#pragma once

#include <cstdint>

#include "core/tensor.hpp"

namespace tf::ops {

// In-place optimizer updates on contiguous float32 tensors of identical shape.

// d = grad + weight_decay * p; buf = momentum * buf + d; p -= lr * buf
void sgd_step(const Tensor& param, const Tensor& grad, const Tensor& momentum_buf, float lr, float momentum,
              float weight_decay);

// Decoupled weight decay (Loshchilov & Hutter); `step` counts from 1.
void adamw_step(const Tensor& param, const Tensor& grad, const Tensor& exp_avg, const Tensor& exp_avg_sq, float lr,
                float beta1, float beta2, float eps, float weight_decay, std::int64_t step);

}  // namespace tf::ops
