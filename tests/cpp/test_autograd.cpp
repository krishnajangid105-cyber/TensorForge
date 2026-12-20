#include <gtest/gtest.h>

#include <cmath>

#include "autograd/functions.hpp"
#include "ops/elementwise.hpp"

using tf::Shape;
using tf::Tensor;
namespace ag = tf::autograd;

namespace {

Tensor leaf(const Shape& shape, std::initializer_list<float> values) {
  Tensor t = Tensor::empty(shape);
  std::copy(values.begin(), values.end(), t.data<float>());
  t.set_requires_grad(true);
  return t;
}

}  // namespace

TEST(Autograd, ProductRuleThroughSharedLeaf) {
  Tensor a = leaf({2}, {2.0f, 3.0f});
  Tensor b = leaf({2}, {5.0f, 7.0f});
  ag::backward(ag::sum(ag::add(ag::mul(a, b), a)));
  EXPECT_FLOAT_EQ(a.grad().data<float>()[0], 6.0f);
  EXPECT_FLOAT_EQ(a.grad().data<float>()[1], 8.0f);
  EXPECT_FLOAT_EQ(b.grad().data<float>()[1], 3.0f);
}

TEST(Autograd, DiamondGraphRunsSharedNodeOnce) {
  Tensor x = leaf({1}, {3.0f});
  Tensor y = ag::mul(x, x);
  ag::backward(ag::sum(ag::add(y, y)));
  EXPECT_FLOAT_EQ(x.grad().data<float>()[0], 12.0f);
}

TEST(Autograd, BroadcastGradientsAreReducedToOperandShape) {
  Tensor a = leaf({3, 1}, {1, 2, 3});
  Tensor b = leaf({4}, {1, 1, 1, 1});
  ag::backward(ag::sum(ag::mul(a, b)));
  EXPECT_EQ(a.grad().shape(), (Shape{3, 1}));
  EXPECT_EQ(b.grad().shape(), (Shape{4}));
  EXPECT_FLOAT_EQ(a.grad().data<float>()[2], 4.0f);
  EXPECT_FLOAT_EQ(b.grad().data<float>()[0], 6.0f);
}

TEST(Autograd, NoGradGuardSuppressesRecording) {
  Tensor x = leaf({2}, {1, 2});
  {
    ag::NoGradGuard guard;
    EXPECT_FALSE(ag::mul(x, x).requires_grad());
  }
  EXPECT_TRUE(ag::mul(x, x).requires_grad());
}

TEST(Autograd, ConstantsDoNotRecord) {
  Tensor c = Tensor::full({2}, 1.0);
  EXPECT_FALSE(ag::exp(c).requires_grad());
}

TEST(Autograd, SecondBackwardWithoutRetainThrows) {
  Tensor x = leaf({1}, {2.0f});
  Tensor loss = ag::sum(ag::mul(x, x));
  ag::backward(loss, {}, true);
  ag::backward(loss);
  EXPECT_FLOAT_EQ(x.grad().data<float>()[0], 8.0f);
  EXPECT_THROW(ag::backward(loss), std::runtime_error);
}

TEST(Autograd, NonScalarRootNeedsExplicitGradient) {
  Tensor x = leaf({2}, {1, 2});
  EXPECT_THROW(ag::backward(ag::exp(x)), std::runtime_error);
  ag::backward(ag::mul(x, x), Tensor::full({2}, 1.0));
  EXPECT_FLOAT_EQ(x.grad().data<float>()[1], 4.0f);
}

TEST(Autograd, GraphMemoryIsReleasedAfterBackward) {
  Tensor x = leaf({256}, {});
  const auto before = tf::global_arena().stats().bytes_in_use;
  for (int i = 0; i < 10; ++i) {
    Tensor loss = ag::sum(ag::exp(ag::tanh(ag::mul(x, x))));
    ag::backward(loss);
  }
  EXPECT_LE(tf::global_arena().stats().bytes_in_use, before + 4096);
}

TEST(Autograd, CrossEntropyGradientIsSoftmaxMinusOneHot) {
  Tensor logits = leaf({1, 3}, {1.0f, 2.0f, 3.0f});
  Tensor target = Tensor::zeros({1}, tf::DType::Int32);
  target.data<std::int32_t>()[0] = 2;
  ag::backward(ag::cross_entropy(logits, target));
  const float z = std::exp(1.0f) + std::exp(2.0f) + std::exp(3.0f);
  EXPECT_NEAR(logits.grad().data<float>()[0], std::exp(1.0f) / z, 1e-6);
  EXPECT_NEAR(logits.grad().data<float>()[2], std::exp(3.0f) / z - 1.0f, 1e-6);
}
