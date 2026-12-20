#include "ops/optim.hpp"

#include <cmath>
#include <initializer_list>
#include <stdexcept>

namespace tf::ops {

namespace {
void check_same(std::initializer_list<const Tensor*> tensors) {
  const Tensor& first = **tensors.begin();
  for (const Tensor* t : tensors) {
    if (t->dtype() != DType::Float32 || !t->is_contiguous() || t->shape() != first.shape()) {
      throw std::invalid_argument("optimizer tensors must be contiguous float32 with identical shapes");
    }
  }
}
}  // namespace

void sgd_step(const Tensor& param, const Tensor& grad, const Tensor& momentum_buf, float lr, float momentum,
              float weight_decay) {
  check_same({&param, &grad, &momentum_buf});
  float* p = param.data<float>();
  const float* g = grad.data<float>();
  float* buf = momentum_buf.data<float>();
  const std::int64_t n = param.numel();
#pragma omp parallel for simd schedule(static) if (n >= (1 << 15))
  for (std::int64_t i = 0; i < n; ++i) {
    const float d = g[i] + weight_decay * p[i];
    buf[i] = momentum * buf[i] + d;
    p[i] -= lr * buf[i];
  }
}

void adamw_step(const Tensor& param, const Tensor& grad, const Tensor& exp_avg, const Tensor& exp_avg_sq, float lr,
                float beta1, float beta2, float eps, float weight_decay, std::int64_t step) {
  check_same({&param, &grad, &exp_avg, &exp_avg_sq});
  if (step < 1) throw std::invalid_argument("adamw step must be >= 1");
  float* p = param.data<float>();
  const float* g = grad.data<float>();
  float* m = exp_avg.data<float>();
  float* v = exp_avg_sq.data<float>();
  const float bias1 = 1.0f - std::pow(beta1, static_cast<float>(step));
  const float bias2_sqrt = std::sqrt(1.0f - std::pow(beta2, static_cast<float>(step)));
  const float decay = 1.0f - lr * weight_decay;
  const float step_size = lr / bias1;
  const std::int64_t n = param.numel();
#pragma omp parallel for simd schedule(static) if (n >= (1 << 15))
  for (std::int64_t i = 0; i < n; ++i) {
    m[i] = beta1 * m[i] + (1.0f - beta1) * g[i];
    v[i] = beta2 * v[i] + (1.0f - beta2) * g[i] * g[i];
    const float denom = std::sqrt(v[i]) / bias2_sqrt + eps;
    p[i] = p[i] * decay - step_size * m[i] / denom;
  }
}

}  // namespace tf::ops
