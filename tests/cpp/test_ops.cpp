#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "ops/elementwise.hpp"
#include "ops/gemm.hpp"

using tf::Shape;
using tf::Tensor;
using tf::ops::GemmBackend;

namespace {

Tensor random_tensor(const Shape& shape, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  Tensor t = Tensor::empty(shape);
  for (std::int64_t i = 0; i < t.numel(); ++i) t.data<float>()[i] = dist(rng);
  return t;
}

std::vector<float> values(const Tensor& t) {
  const Tensor c = t.clone();
  return {c.data<float>(), c.data<float>() + c.numel()};
}

}  // namespace

TEST(Gemm, AllBackendsMatchDoubleReference) {
  const std::vector<std::array<std::int64_t, 3>> sizes = {
      {1, 1, 1}, {1, 9, 4}, {9, 1, 4}, {13, 17, 19}, {64, 64, 64}, {67, 65, 63}, {97, 130, 257}, {6, 16, 512}};
  for (const auto& [m, n, k] : sizes) {
    const Tensor a = random_tensor({m, k}, 1);
    const Tensor b = random_tensor({k, n}, 2);
    std::vector<double> ref(static_cast<std::size_t>(m * n), 0.0);
    for (std::int64_t i = 0; i < m; ++i)
      for (std::int64_t p = 0; p < k; ++p)
        for (std::int64_t j = 0; j < n; ++j)
          ref[static_cast<std::size_t>(i * n + j)] +=
              static_cast<double>(a.data<float>()[i * k + p]) * static_cast<double>(b.data<float>()[p * n + j]);
    for (GemmBackend backend : {GemmBackend::Naive, GemmBackend::Tiled, GemmBackend::SimdOmp}) {
      const auto got = values(tf::ops::matmul(a, b, backend));
      for (std::size_t i = 0; i < got.size(); ++i) {
        ASSERT_NEAR(got[i], ref[i], 1e-4) << "m=" << m << " n=" << n << " k=" << k << " idx=" << i;
      }
    }
  }
}

TEST(Gemm, HonorsLeadingDimensionsAndOverwritesC) {
  const Tensor a = random_tensor({8, 12}, 3);
  const Tensor b = random_tensor({12, 20}, 4);
  const Tensor expected = tf::ops::matmul(a.slice(1, 2, 9), b.slice(0, 2, 9).slice(1, 4, 15), GemmBackend::Naive);
  for (GemmBackend backend : {GemmBackend::Naive, GemmBackend::Tiled, GemmBackend::SimdOmp}) {
    Tensor c = Tensor::full({8, 11}, 99.0);
    tf::ops::gemm(backend, 8, 11, 7, a.data<float>() + 2, 12, b.data<float>() + 2 * 20 + 4, 20, c.data<float>(), 11);
    const auto got = values(c);
    const auto want = values(expected);
    for (std::size_t i = 0; i < got.size(); ++i) ASSERT_NEAR(got[i], want[i], 1e-5);
  }
}

TEST(Elementwise, BroadcastAddProducesContiguousResult) {
  Tensor a = Tensor::full({3, 1}, 1.0);
  Tensor b = Tensor::full({4}, 2.0);
  Tensor out = tf::ops::add(a, b);
  EXPECT_EQ(out.shape(), (Shape{3, 4}));
  EXPECT_TRUE(out.is_contiguous());
  for (float v : values(out)) EXPECT_FLOAT_EQ(v, 3.0f);
}

TEST(Elementwise, TransposedOperandsAreHandled) {
  const Tensor a = random_tensor({5, 7}, 5);
  const Tensor out = tf::ops::mul(a.transpose(0, 1), a.transpose(0, 1));
  const Tensor ref = tf::ops::mul(a.transpose(0, 1).clone(), a.transpose(0, 1).clone());
  EXPECT_EQ(values(out), values(ref));
}

TEST(Elementwise, ActivationsMatchClosedForms) {
  const Tensor x = random_tensor({64}, 6);
  const auto relu = values(tf::ops::relu(x));
  const auto silu = values(tf::ops::silu(x));
  const auto gelu = values(tf::ops::gelu(x));
  for (std::int64_t i = 0; i < 64; ++i) {
    const double v = x.data<float>()[i];
    EXPECT_NEAR(relu[static_cast<std::size_t>(i)], std::max(v, 0.0), 1e-7);
    EXPECT_NEAR(silu[static_cast<std::size_t>(i)], v / (1.0 + std::exp(-v)), 1e-6);
    EXPECT_NEAR(gelu[static_cast<std::size_t>(i)], 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0))), 1e-6);
  }
}

TEST(Reductions, SumMeanMaxOverAxes) {
  Tensor x = Tensor::empty({2, 3});
  const float data[] = {1, 5, 3, 4, 2, 6};
  std::copy(data, data + 6, x.data<float>());
  EXPECT_EQ(values(tf::ops::sum(x, {0})), (std::vector<float>{5, 7, 9}));
  EXPECT_EQ(values(tf::ops::sum(x, {1})), (std::vector<float>{9, 12}));
  EXPECT_EQ(values(tf::ops::mean(x, {-1}, true)), (std::vector<float>{3, 4}));
  EXPECT_EQ(tf::ops::mean(x, {-1}, true).shape(), (Shape{2, 1}));
  EXPECT_EQ(values(tf::ops::max(x, {1})), (std::vector<float>{5, 6}));
  EXPECT_EQ(values(tf::ops::max(x)), (std::vector<float>{6}));
  EXPECT_EQ(tf::ops::sum(x).ndim(), 0);
  EXPECT_THROW(tf::ops::sum(x, {2}), std::out_of_range);
  EXPECT_THROW(tf::ops::sum(x, {1, -1}), std::invalid_argument);
}

TEST(Reductions, WorkOnTransposedViews) {
  const Tensor a = random_tensor({6, 4}, 7);
  const auto direct = values(tf::ops::sum(a, {0}));
  const auto via_t = values(tf::ops::sum(a.transpose(0, 1), {1}));
  ASSERT_EQ(direct.size(), via_t.size());
  for (std::size_t i = 0; i < direct.size(); ++i) EXPECT_NEAR(direct[i], via_t[i], 1e-6);
}
