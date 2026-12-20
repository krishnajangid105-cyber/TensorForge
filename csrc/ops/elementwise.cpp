#include "ops/elementwise.hpp"
#include "ops/activation.hpp"
#include "ops/strided_loop.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tf::ops {

using detail::for_each_row;
using detail::make_plan;

namespace {

void require_float(const Tensor& t) {
  if (t.dtype() != DType::Float32) throw std::invalid_argument("operation requires a float32 tensor");
}

template <class Op>
Tensor binary(const Tensor& a, const Tensor& b, Op op) {
  require_float(a);
  require_float(b);
  const Shape shape = broadcast_shapes(a.shape(), b.shape());
  Tensor out = Tensor::empty(shape);
  const Tensor ea = a.expand(shape);
  const Tensor eb = b.expand(shape);
  const auto plan = make_plan<3>(shape, {contiguous_strides(shape), ea.strides(), eb.strides()});
  float* const po = out.data<float>();
  const float* const pa = ea.data<float>();
  const float* const pb = eb.data<float>();

  for_each_row<3>(plan, true, [&](const auto& off, std::int64_t n, const auto& st) {
    float* __restrict o = po + off[0];
    const float* x = pa + off[1];
    const float* y = pb + off[2];
    if (st[1] == 1 && st[2] == 1) {
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(x[i], y[i]);
    } else if (st[1] == 1 && st[2] == 0) {
      const float s = y[0];
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(x[i], s);
    } else if (st[1] == 0 && st[2] == 1) {
      const float s = x[0];
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(s, y[i]);
    } else {
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(x[i * st[1]], y[i * st[2]]);
    }
  });
  return out;
}

template <class Op>
Tensor unary(const Tensor& x, Op op) {
  require_float(x);
  Tensor out = Tensor::empty(x.shape());
  const auto plan = make_plan<2>(x.shape(), {contiguous_strides(x.shape()), x.strides()});
  float* const po = out.data<float>();
  const float* const px = x.data<float>();

  for_each_row<2>(plan, true, [&](const auto& off, std::int64_t n, const auto& st) {
    float* __restrict o = po + off[0];
    const float* v = px + off[1];
    if (st[1] == 1) {
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(v[i]);
    } else {
      for (std::int64_t i = 0; i < n; ++i) o[i] = op(v[i * st[1]]);
    }
  });
  return out;
}

struct SumOp {
  static constexpr float init = 0.0f;
  static float apply(float a, float b) { return a + b; }
};

struct MaxOp {
  static constexpr float init = -std::numeric_limits<float>::infinity();
  static float apply(float a, float b) { return a > b ? a : b; }
};

struct ReduceSpec {
  Shape keep_shape;
  Shape out_shape;
  Shape out_strides;
  std::int64_t count;
};

ReduceSpec make_reduce_spec(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  const std::int64_t nd = x.ndim();
  std::vector<bool> reduced(static_cast<std::size_t>(nd), dims.empty());
  for (std::int64_t d : dims) {
    if (d < -nd || d >= nd) throw std::out_of_range("reduction axis out of range");
    const auto ud = static_cast<std::size_t>(d < 0 ? d + nd : d);
    if (reduced[ud]) throw std::invalid_argument("duplicate reduction axis");
    reduced[ud] = true;
  }
  ReduceSpec spec;
  spec.count = 1;
  for (std::size_t d = 0; d < reduced.size(); ++d) {
    spec.keep_shape.push_back(reduced[d] ? 1 : x.shape()[d]);
    if (reduced[d]) {
      spec.count *= x.shape()[d];
    } else {
      spec.out_shape.push_back(x.shape()[d]);
    }
  }
  if (keepdim) spec.out_shape = spec.keep_shape;
  spec.out_strides = contiguous_strides(spec.keep_shape);
  for (std::size_t d = 0; d < reduced.size(); ++d) {
    if (reduced[d]) spec.out_strides[d] = 0;
  }
  return spec;
}

// Treats the reduction as a strided write with zero output stride along the
// reduced axes, so the input is always walked in memory order.
template <class Op>
Tensor reduce(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  require_float(x);
  const ReduceSpec spec = make_reduce_spec(x, dims, keepdim);
  Tensor out = Tensor::full(spec.keep_shape, Op::init);
  const auto plan = make_plan<2>(x.shape(), {spec.out_strides, x.strides()});
  float* const po = out.data<float>();
  const float* const px = x.data<float>();

  for_each_row<2>(plan, false, [&](const auto& off, std::int64_t n, const auto& st) {
    float* o = po + off[0];
    const float* v = px + off[1];
    if (st[0] == 0) {
      float acc = o[0];
      if constexpr (std::is_same_v<Op, SumOp>) {
#pragma omp simd reduction(+ : acc)
        for (std::int64_t i = 0; i < n; ++i) acc += v[i * st[1]];
      } else {
#pragma omp simd reduction(max : acc)
        for (std::int64_t i = 0; i < n; ++i) acc = Op::apply(acc, v[i * st[1]]);
      }
      o[0] = acc;
    } else if (st[0] == 1 && st[1] == 1) {
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) o[i] = Op::apply(o[i], v[i]);
    } else {
      for (std::int64_t i = 0; i < n; ++i) o[i * st[0]] = Op::apply(o[i * st[0]], v[i * st[1]]);
    }
  });
  return out.view(spec.out_shape);
}

}  // namespace

Tensor add(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](float x, float y) { return x + y; });
}
Tensor sub(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](float x, float y) { return x - y; });
}
Tensor mul(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](float x, float y) { return x * y; });
}
Tensor div(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](float x, float y) { return x / y; });
}

Tensor exp(const Tensor& x) {
  return unary(x, [](float v) { return std::exp(v); });
}
Tensor log(const Tensor& x) {
  return unary(x, [](float v) { return std::log(v); });
}
Tensor tanh(const Tensor& x) {
  return unary(x, [](float v) { return std::tanh(v); });
}
Tensor relu(const Tensor& x) {
  return unary(x, [](float v) { return v > 0.0f ? v : 0.0f; });
}
Tensor silu(const Tensor& x) {
  return unary(x, [](float v) { return silu_scalar(v); });
}
Tensor gelu(const Tensor& x) {
  return unary(x, [](float v) { return gelu_scalar(v); });
}

Tensor eq(const Tensor& a, const Tensor& b) {
  return binary(a, b, [](float x, float y) { return x == y ? 1.0f : 0.0f; });
}
Tensor relu_backward(const Tensor& grad, const Tensor& x) {
  return binary(grad, x, [](float g, float v) { return v > 0.0f ? g : 0.0f; });
}
Tensor tanh_backward(const Tensor& grad, const Tensor& y) {
  return binary(grad, y, [](float g, float t) { return g * (1.0f - t * t); });
}
Tensor silu_backward(const Tensor& grad, const Tensor& x) {
  return binary(grad, x, [](float g, float v) {
    const float s = 1.0f / (1.0f + std::exp(-v));
    return g * s * (1.0f + v * (1.0f - s));
  });
}
Tensor gelu_backward(const Tensor& grad, const Tensor& x) {
  return binary(grad, x, [](float g, float v) {
    const float cdf = 0.5f * (1.0f + std::erf(v * 0.70710678118654752f));
    const float pdf = 0.39894228040143268f * std::exp(-0.5f * v * v);
    return g * (cdf + v * pdf);
  });
}

void copy_(const Tensor& dst, const Tensor& src) {
  require_float(dst);
  require_float(src);
  const Tensor expanded = src.expand(dst.shape());
  const auto plan = make_plan<2>(dst.shape(), {dst.strides(), expanded.strides()});
  float* const pd = dst.data<float>();
  const float* const ps = expanded.data<float>();
  for_each_row<2>(plan, false, [&](const auto& off, std::int64_t n, const auto& st) {
    for (std::int64_t i = 0; i < n; ++i) pd[off[0] + i * st[0]] = ps[off[1] + i * st[1]];
  });
}

Tensor sum(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  return reduce<SumOp>(x, dims, keepdim);
}

Tensor mean(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  const ReduceSpec spec = make_reduce_spec(x, dims, keepdim);
  Tensor out = reduce<SumOp>(x, dims, keepdim);
  const float inv = 1.0f / static_cast<float>(spec.count);
  float* p = out.data<float>();
  const std::int64_t n = out.numel();
#pragma omp simd
  for (std::int64_t i = 0; i < n; ++i) p[i] *= inv;
  return out;
}

Tensor max(const Tensor& x, const std::vector<std::int64_t>& dims, bool keepdim) {
  if (make_reduce_spec(x, dims, keepdim).count == 0) throw std::invalid_argument("max of an empty reduction");
  return reduce<MaxOp>(x, dims, keepdim);
}

}  // namespace tf::ops
