#include <gtest/gtest.h>

#include <cmath>

#include "autograd/functions.hpp"
#include "compiler/ir.hpp"
#include "core/random.hpp"
#include "ops/elementwise.hpp"
#include "ops/fused.hpp"
#include "ops/gemm.hpp"

using tf::Shape;
using tf::Tensor;
namespace ops = tf::ops;
namespace ag = tf::autograd;
namespace cc = tf::compiler;

namespace {

void expect_close(const Tensor& a, const Tensor& b, float atol = 1e-5f) {
  ASSERT_EQ(a.shape(), b.shape());
  const Tensor x = a.contiguous();
  const Tensor y = b.contiguous();
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    ASSERT_NEAR(x.data<float>()[i], y.data<float>()[i], atol + 1e-5f * std::abs(y.data<float>()[i])) << "at " << i;
  }
}

float apply_act(ops::Activation act, float v) {
  switch (act) {
    case ops::Activation::Relu: return v > 0 ? v : 0;
    case ops::Activation::Gelu: return ops::gelu_scalar(v);
    case ops::Activation::Silu: return ops::silu_scalar(v);
    case ops::Activation::Tanh: return std::tanh(v);
    case ops::Activation::None: return v;
  }
  return v;
}

}  // namespace

TEST(FusedKernels, MatmulBiasActMatchesReferenceAcrossShapesAndActivations) {
  tf::manual_seed(31);
  const std::vector<std::array<std::int64_t, 3>> sizes = {{1, 1, 1}, {5, 7, 3}, {13, 37, 19}, {64, 64, 64}, {7, 17, 300}, {97, 130, 513}};
  for (const auto& [m, n, k] : sizes) {
    const Tensor a = tf::randn({m, k});
    const Tensor b = tf::randn({k, n});
    const Tensor bias = tf::randn({n});
    const Tensor plain = ops::matmul(a, b, ops::GemmBackend::Naive);
    for (auto act : {ops::Activation::None, ops::Activation::Relu, ops::Activation::Gelu, ops::Activation::Silu,
                     ops::Activation::Tanh}) {
      const Tensor got = ops::matmul_bias_act(a, b, bias, act);
      Tensor want = Tensor::empty({m, n});
      for (std::int64_t i = 0; i < m; ++i)
        for (std::int64_t j = 0; j < n; ++j)
          want.data<float>()[i * n + j] = apply_act(act, plain.data<float>()[i * n + j] + bias.data<float>()[j]);
      expect_close(got, want, 2e-4f);
    }
    expect_close(ops::matmul_bias_act(a, b, Tensor(), ops::Activation::None), plain, 2e-4f);
  }
}

TEST(FusedKernels, MatmulBiasActHandlesZeroInnerDimensionAndStridedOperands) {
  const Tensor bias = Tensor::full({3}, 2.0);
  const Tensor out = ops::matmul_bias_act(Tensor::zeros({4, 0}), Tensor::zeros({0, 3}), bias, ops::Activation::Relu);
  for (std::int64_t i = 0; i < out.numel(); ++i) EXPECT_EQ(out.data<float>()[i], 2.0f);

  tf::manual_seed(2);
  const Tensor a = tf::randn({6, 9});
  const Tensor b = tf::randn({4, 9});
  expect_close(ops::matmul_bias_act(a, b.transpose(0, 1), Tensor(), ops::Activation::None), ops::matmul(a, b.transpose(0, 1)), 1e-4f);
  EXPECT_THROW(ops::matmul_bias_act(a, b, Tensor(), ops::Activation::None), std::invalid_argument);
  EXPECT_THROW(ops::matmul_bias_act(a, b.transpose(0, 1), Tensor::zeros({5}), ops::Activation::None), std::invalid_argument);
}

TEST(FusedKernels, ElementwiseProgramMatchesSequentialOps) {
  tf::manual_seed(4);
  const Tensor a = tf::randn({7, 600});
  const Tensor b = tf::randn({600});
  // relu(a * b + a) - exp(b) with registers: 0=a 1=b, 2=a*b 3=2+a 4=relu 5=exp(b) 6=4-5
  const std::vector<ops::EwStep> program = {{ops::EwOp::Mul, 0, 1}, {ops::EwOp::Add, 2, 0}, {ops::EwOp::Relu, 3, 0},
                                           {ops::EwOp::Exp, 1, 0}, {ops::EwOp::Sub, 4, 5}};
  const Tensor got = ops::fused_elementwise(program, {a, b});
  const Tensor want = ops::sub(ops::relu(ops::add(ops::mul(a, b), a)), ops::exp(b));
  expect_close(got, want);
}

TEST(FusedKernels, ElementwiseValidatesPrograms) {
  const Tensor a = Tensor::full({4}, 1.0);
  EXPECT_THROW(ops::fused_elementwise({}, {a}), std::invalid_argument);
  EXPECT_THROW(ops::fused_elementwise({{ops::EwOp::Add, 0, 5}}, {a}), std::invalid_argument);
  EXPECT_THROW(ops::fused_elementwise({{ops::EwOp::Exp, 0, 0}}, {}), std::invalid_argument);
  EXPECT_THROW(ops::fused_elementwise({{ops::EwOp::Exp, 0, 0}}, {Tensor::zeros({2}, tf::DType::Int32)}), std::invalid_argument);
}

TEST(Compiler, TraceOptimizeAndRunMatchesEager) {
  tf::manual_seed(8);
  const Tensor w = tf::randn({8, 16});
  const Tensor bias = tf::randn({8});
  const Tensor x = tf::randn({5, 16});

  const auto model = [&](const Tensor& in) {
    return ag::mul(ag::relu(ag::add(ag::matmul(in, ag::transpose(w, 0, 1)), bias)), Tensor::full({}, 0.5));
  };
  const Tensor expected = model(x);

  cc::Tracer tracer;
  tracer.start();
  tracer.output(model(tracer.input(x)));
  tracer.stop();
  cc::Graph graph = tracer.graph();
  const cc::PassStats stats = cc::optimize(graph);

  EXPECT_EQ(stats.fused_matmul, 1);
  EXPECT_EQ(stats.folded, 1);
  EXPECT_EQ(graph.op_counts().count("matmul"), 0u);
  EXPECT_EQ(graph.op_counts().at("fused_matmul"), 1);
  EXPECT_EQ(graph.op_counts().at("mul"), 1);  // the scalar scale stays a separate node
  const auto out = graph.run({x});
  ASSERT_EQ(out.size(), 1u);
  expect_close(out[0], expected, 1e-4f);
  EXPECT_NE(graph.dump().find("fused_matmul"), std::string::npos);
}

TEST(Compiler, UnsupportedOpThrowsAndTracerCleansUp) {
  cc::Tracer tracer;
  const Tensor x = tf::randn({4, 4});
  tracer.start();
  EXPECT_THROW(static_cast<void>(ag::select(tracer.input(x), 0, 1)), std::runtime_error);
  tracer.stop();
  EXPECT_TRUE(ag::grad_enabled());
  Tensor leaf = Tensor::full({2}, 1.0);
  leaf.set_requires_grad(true);
  EXPECT_TRUE(ag::mul(leaf, leaf).requires_grad());
  tracer.start();
  EXPECT_THROW(tracer.start(), std::logic_error);
  tracer.stop();
}

TEST(Compiler, GraphRunValidatesInputsAndFreesIntermediates) {
  const Tensor x = tf::randn({32, 32});
  cc::Tracer tracer;
  tracer.start();
  Tensor h = tracer.input(x);
  for (int i = 0; i < 6; ++i) h = ag::tanh(ag::add(h, h));
  tracer.output(h);
  tracer.stop();
  cc::Graph graph = tracer.graph();
  EXPECT_THROW(static_cast<void>(graph.run({})), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(graph.run({tf::randn({3, 3})})), std::invalid_argument);

  const auto before = tf::global_arena().stats().bytes_in_use;
  {
    const auto out = graph.run({x});
    const auto held = tf::global_arena().stats().bytes_in_use - before;
    EXPECT_LE(held, 2 * 32 * 32 * sizeof(float) * 2) << "at most the output plus allocator rounding survives";
  }
  EXPECT_EQ(tf::global_arena().stats().bytes_in_use, before);
}
