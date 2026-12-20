#include "ops/fused.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "ops/gemm.hpp"
#include "ops/strided_loop.hpp"

namespace tf::ops {

namespace {

constexpr std::int64_t kBlock = 256;
constexpr std::size_t kMaxRegisters = kMaxFusedInputs + kMaxFusedSteps;

void run_step(const EwStep& step, const float* __restrict a, const float* __restrict b, float* __restrict dst,
              std::int64_t n) {
  switch (step.op) {
    case EwOp::Add:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = a[i] + b[i];
      return;
    case EwOp::Sub:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = a[i] - b[i];
      return;
    case EwOp::Mul:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = a[i] * b[i];
      return;
    case EwOp::Div:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = a[i] / b[i];
      return;
    case EwOp::Neg:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = -a[i];
      return;
    case EwOp::Exp:
      for (std::int64_t i = 0; i < n; ++i) dst[i] = std::exp(a[i]);
      return;
    case EwOp::Log:
      for (std::int64_t i = 0; i < n; ++i) dst[i] = std::log(a[i]);
      return;
    case EwOp::Tanh:
      for (std::int64_t i = 0; i < n; ++i) dst[i] = std::tanh(a[i]);
      return;
    case EwOp::Relu:
#pragma omp simd
      for (std::int64_t i = 0; i < n; ++i) dst[i] = a[i] > 0.0f ? a[i] : 0.0f;
      return;
    case EwOp::Silu:
      for (std::int64_t i = 0; i < n; ++i) dst[i] = silu_scalar(a[i]);
      return;
    case EwOp::Gelu:
      for (std::int64_t i = 0; i < n; ++i) dst[i] = gelu_scalar(a[i]);
      return;
  }
}

template <std::size_t K>
Tensor run_fused(const std::vector<EwStep>& program, const std::vector<Tensor>& inputs, const Shape& shape) {
  Tensor out = Tensor::empty(shape);
  std::array<Tensor, K> expanded;
  std::array<Shape, K + 1> strides;
  strides[0] = contiguous_strides(shape);
  for (std::size_t k = 0; k < K; ++k) {
    expanded[k] = inputs[k].expand(shape);
    strides[k + 1] = expanded[k].strides();
  }
  const auto plan = detail::make_plan<K + 1>(shape, strides);
  float* const po = out.data<float>();
  std::array<const float*, K> bases;
  for (std::size_t k = 0; k < K; ++k) bases[k] = expanded[k].template data<float>();
  const std::size_t last = program.size() - 1;

  detail::for_each_row<K + 1>(plan, true, [&](const auto& off, std::int64_t n, const auto& st) {
    alignas(32) float scratch_in[K][kBlock];
    alignas(32) float scratch[kMaxFusedSteps][kBlock];
    const float* regs[kMaxRegisters];
    for (std::int64_t base = 0; base < n; base += kBlock) {
      const std::int64_t tb = std::min(kBlock, n - base);
      for (std::size_t k = 0; k < K; ++k) {
        const float* src = bases[k] + off[k + 1];
        const std::int64_t stride = st[k + 1];
        if (stride == 1) {
          regs[k] = src + base;
        } else if (stride == 0) {
          std::fill_n(scratch_in[k], tb, src[0]);
          regs[k] = scratch_in[k];
        } else {
          for (std::int64_t i = 0; i < tb; ++i) scratch_in[k][i] = src[(base + i) * stride];
          regs[k] = scratch_in[k];
        }
      }
      for (std::size_t j = 0; j < program.size(); ++j) {
        const EwStep& step = program[j];
        float* dst = j == last ? po + off[0] + base : scratch[j];
        const float* rb = is_unary(step.op) ? regs[step.a] : regs[step.b];
        run_step(step, regs[step.a], rb, dst, tb);
        regs[K + j] = dst;
      }
    }
  });
  return out;
}

}  // namespace

Tensor fused_elementwise(const std::vector<EwStep>& program, const std::vector<Tensor>& inputs) {
  if (inputs.empty() || inputs.size() > kMaxFusedInputs || program.empty() || program.size() > kMaxFusedSteps) {
    throw std::invalid_argument("fused_elementwise: unsupported program size");
  }
  Shape shape = inputs[0].shape();
  for (const Tensor& t : inputs) {
    if (t.dtype() != DType::Float32) throw std::invalid_argument("fused_elementwise requires float32 inputs");
    shape = broadcast_shapes(shape, t.shape());
  }
  const int k = static_cast<int>(inputs.size());
  for (std::size_t j = 0; j < program.size(); ++j) {
    const int limit = k + static_cast<int>(j);
    if (program[j].a < 0 || program[j].a >= limit || (!is_unary(program[j].op) && (program[j].b < 0 || program[j].b >= limit))) {
      throw std::invalid_argument("fused_elementwise: operand refers to an undefined register");
    }
  }
  switch (inputs.size()) {
    case 1:
      return run_fused<1>(program, inputs, shape);
    case 2:
      return run_fused<2>(program, inputs, shape);
    case 3:
      return run_fused<3>(program, inputs, shape);
    default:
      return run_fused<4>(program, inputs, shape);
  }
}

Tensor matmul_bias_act(const Tensor& a, const Tensor& b, const Tensor& bias, Activation act) {
  if (a.dtype() != DType::Float32 || b.dtype() != DType::Float32 || a.ndim() != 2 || b.ndim() != 2) {
    throw std::invalid_argument("matmul_bias_act expects 2-D float32 operands");
  }
  const std::int64_t m = a.size(0);
  const std::int64_t k = a.size(1);
  const std::int64_t n = b.size(1);
  if (b.size(0) != k) throw std::invalid_argument("matmul_bias_act inner dimensions do not match");
  Tensor bias_c;
  if (bias.defined()) {
    if (bias.dtype() != DType::Float32 || bias.numel() != n) {
      throw std::invalid_argument("matmul_bias_act bias must have one element per output column");
    }
    bias_c = bias.contiguous();
  }
  Tensor out = Tensor::empty({m, n});
  gemm_strided(m, n, k, a.data<float>(), a.strides()[0], a.strides()[1], b.data<float>(), b.strides()[0], b.strides()[1],
               out.data<float>(), n, Epilogue{bias_c.defined() ? bias_c.data<float>() : nullptr, act});
  return out;
}

}  // namespace tf::ops
