#pragma once

#include <cstdint>
#include <vector>

#include "core/tensor.hpp"
#include "ops/activation.hpp"

namespace tf::ops {

enum class EwOp : std::uint8_t { Add, Sub, Mul, Div, Neg, Exp, Log, Tanh, Relu, Silu, Gelu };

[[nodiscard]] constexpr bool is_unary(EwOp op) noexcept { return op >= EwOp::Neg; }

// One step of an elementwise expression. Operands index a register file whose
// first K entries are the external inputs and whose entry K+j is step j's
// result; the last step produces the output. `b` is ignored for unary ops.
struct EwStep {
  EwOp op;
  int a;
  int b;
};

inline constexpr std::size_t kMaxFusedInputs = 4;
inline constexpr std::size_t kMaxFusedSteps = 16;

// Evaluates the whole expression in a single pass over the (broadcast) inputs:
// intermediates live in small stack tiles and never reach main memory.
[[nodiscard]] Tensor fused_elementwise(const std::vector<EwStep>& program, const std::vector<Tensor>& inputs);

// act(a @ b + bias) for 2-D float32 operands, with bias (length n, optional)
// and activation applied in the GEMM tile epilogue.
[[nodiscard]] Tensor matmul_bias_act(const Tensor& a, const Tensor& b, const Tensor& bias, Activation act);

}  // namespace tf::ops
