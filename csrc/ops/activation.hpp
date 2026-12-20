#pragma once

#include <cmath>
#include <cstdint>

namespace tf::ops {

enum class Activation : std::uint8_t { None, Relu, Gelu, Silu, Tanh };

inline float gelu_scalar(float v) { return 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f)); }
inline float silu_scalar(float v) { return v / (1.0f + std::exp(-v)); }

// Applies `act` in place; one switch per call keeps the inner loops vectorizable.
inline void activate_inplace(Activation act, float* p, std::int64_t n) {
  switch (act) {
    case Activation::None:
      return;
    case Activation::Relu:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) p[i] = p[i] > 0.0f ? p[i] : 0.0f;
      return;
    case Activation::Gelu:
      for (std::int64_t i = 0; i < n; ++i) p[i] = gelu_scalar(p[i]);
      return;
    case Activation::Silu:
      for (std::int64_t i = 0; i < n; ++i) p[i] = silu_scalar(p[i]);
      return;
    case Activation::Tanh:
      for (std::int64_t i = 0; i < n; ++i) p[i] = std::tanh(p[i]);
      return;
  }
}

}  // namespace tf::ops
