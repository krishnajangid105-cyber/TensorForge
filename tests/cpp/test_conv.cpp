#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "core/random.hpp"
#include "ops/conv2d.hpp"
#include "ops/index.hpp"
#include "ops/normalization.hpp"
#include "ops/optim.hpp"

using tf::Shape;
using tf::Tensor;

namespace {

double dot(const std::vector<float>& a, const std::vector<float>& b) {
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) acc += static_cast<double>(a[i]) * b[i];
  return acc;
}

Tensor naive_conv(const Tensor& x, const Tensor& w, std::int64_t stride, std::int64_t pad) {
  const auto g = tf::ops::conv_geometry(x.shape(), w.shape(), stride, pad);
  Tensor out = Tensor::zeros({g.n, g.o, g.oh, g.ow});
  const float* px = x.data<float>();
  const float* pw = w.data<float>();
  float* po = out.data<float>();
  for (std::int64_t n = 0; n < g.n; ++n)
    for (std::int64_t o = 0; o < g.o; ++o)
      for (std::int64_t oy = 0; oy < g.oh; ++oy)
        for (std::int64_t ox = 0; ox < g.ow; ++ox) {
          double acc = 0.0;
          for (std::int64_t c = 0; c < g.c; ++c)
            for (std::int64_t ky = 0; ky < g.kh; ++ky)
              for (std::int64_t kx = 0; kx < g.kw; ++kx) {
                const std::int64_t iy = oy * stride - pad + ky;
                const std::int64_t ix = ox * stride - pad + kx;
                if (iy < 0 || iy >= g.h || ix < 0 || ix >= g.w) continue;
                acc += static_cast<double>(px[((n * g.c + c) * g.h + iy) * g.w + ix]) *
                       pw[((o * g.c + c) * g.kh + ky) * g.kw + kx];
              }
          po[((n * g.o + o) * g.oh + oy) * g.ow + ox] = static_cast<float>(acc);
        }
  return out;
}

}  // namespace

TEST(Conv, GeometryFollowsStandardFormula) {
  const auto g = tf::ops::conv_geometry({2, 3, 9, 8}, {4, 3, 3, 3}, 2, 1);
  EXPECT_EQ(g.oh, 5);
  EXPECT_EQ(g.ow, 4);
  EXPECT_EQ(g.patch(), 27);
  EXPECT_THROW(static_cast<void>(tf::ops::conv_geometry({1, 3, 9, 8}, {4, 2, 3, 3}, 1, 0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(tf::ops::conv_geometry({1, 1, 2, 2}, {1, 1, 5, 5}, 1, 0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(tf::ops::conv_geometry({1, 1, 4, 4}, {1, 1, 3, 3}, 0, 0)), std::invalid_argument);
}

TEST(Conv, Col2ImIsTheAdjointOfIm2Col) {
  tf::manual_seed(11);
  const std::vector<std::array<std::int64_t, 3>> configs = {{1, 0, 3}, {2, 1, 3}, {3, 2, 5}, {1, 1, 1}};
  for (const auto& [stride, pad, k] : configs) {
    const auto g = tf::ops::conv_geometry({1, 3, 9, 7}, {2, 3, k, k}, stride, pad);
    const Tensor x = tf::randn({3, 9, 7});
    const Tensor y = tf::randn({g.patch(), g.out_area()});
    std::vector<float> cols(static_cast<std::size_t>(y.numel()));
    tf::ops::im2col(x.data<float>(), g, cols.data());
    std::vector<float> image(static_cast<std::size_t>(x.numel()), 0.0f);
    tf::ops::col2im(y.data<float>(), g, image.data());
    const std::vector<float> xv(x.data<float>(), x.data<float>() + x.numel());
    const std::vector<float> yv(y.data<float>(), y.data<float>() + y.numel());
    EXPECT_NEAR(dot(cols, yv), dot(xv, image), 1e-3) << "stride=" << stride << " pad=" << pad << " k=" << k;
  }
}

TEST(Conv, ForwardMatchesNaiveConvolution) {
  tf::manual_seed(5);
  const std::vector<std::array<std::int64_t, 3>> configs = {{1, 0, 3}, {1, 1, 3}, {2, 1, 3}, {2, 2, 5}, {3, 0, 2}};
  for (const auto& [stride, pad, k] : configs) {
    const Tensor x = tf::randn({3, 2, 11, 10});
    const Tensor w = tf::randn({4, 2, k, k});
    const Tensor got = tf::ops::conv2d(x, w, stride, pad);
    const Tensor want = naive_conv(x, w, stride, pad);
    ASSERT_EQ(got.shape(), want.shape());
    for (std::int64_t i = 0; i < got.numel(); ++i) {
      ASSERT_NEAR(got.data<float>()[i], want.data<float>()[i], 1e-4);
    }
  }
}

TEST(Conv, BackwardPassesSatisfyAdjointIdentities) {
  tf::manual_seed(9);
  const Tensor x = tf::randn({2, 3, 8, 8});
  const Tensor w = tf::randn({4, 3, 3, 3});
  const Tensor g = tf::randn({2, 4, 4, 4});
  const Tensor dx = tf::ops::conv2d_backward_input(g, w, x.shape(), 2, 1);
  const Tensor dw = tf::ops::conv2d_backward_weight(g, x, w.shape(), 2, 1);
  const Tensor y = tf::ops::conv2d(x, w, 2, 1);
  const auto inner = [](const Tensor& a, const Tensor& b) {
    double acc = 0.0;
    for (std::int64_t i = 0; i < a.numel(); ++i) acc += static_cast<double>(a.data<float>()[i]) * b.data<float>()[i];
    return acc;
  };
  const double lhs = inner(y, g);
  EXPECT_NEAR(inner(dx, x), lhs, 1e-2 * std::abs(lhs) + 1e-2);
  EXPECT_NEAR(inner(dw, w), lhs, 1e-2 * std::abs(lhs) + 1e-2);
}

TEST(Pool, SelectsWindowMaximaAndRoutesGradients) {
  Tensor x = Tensor::empty({1, 1, 4, 4});
  const float values[] = {1, 2, 5, 3, 4, 9, 1, 1, 0, 0, 7, 2, 8, 6, 3, 4};
  std::copy(values, values + 16, x.data<float>());
  const auto pooled = tf::ops::max_pool2d(x, 2, 2);
  EXPECT_EQ(pooled.out.shape(), (Shape{1, 1, 2, 2}));
  const float expected[] = {9, 5, 8, 7};
  for (int i = 0; i < 4; ++i) EXPECT_EQ(pooled.out.data<float>()[i], expected[i]);
  const Tensor dx = tf::ops::max_pool2d_backward(Tensor::full({1, 1, 2, 2}, 1.0), pooled.indices, x.shape());
  EXPECT_EQ(dx.data<float>()[5], 1.0f);
  EXPECT_EQ(dx.data<float>()[2], 1.0f);
  EXPECT_EQ(dx.data<float>()[12], 1.0f);
  EXPECT_EQ(dx.data<float>()[10], 1.0f);
  float total = 0;
  for (int i = 0; i < 16; ++i) total += dx.data<float>()[i];
  EXPECT_EQ(total, 4.0f);
  EXPECT_THROW(tf::ops::max_pool2d(x, 5, 1), std::invalid_argument);
}

TEST(LayerNorm, OutputsAreStandardizedPerRow) {
  tf::manual_seed(2);
  const Tensor x = tf::randn({6, 32});
  const auto r = tf::ops::layer_norm_forward(x, Tensor::full({32}, 1.0), Tensor::zeros({32}), 1e-5f);
  for (std::int64_t i = 0; i < 6; ++i) {
    double mean = 0.0;
    double var = 0.0;
    for (std::int64_t j = 0; j < 32; ++j) mean += r.out.data<float>()[i * 32 + j];
    mean /= 32;
    for (std::int64_t j = 0; j < 32; ++j) var += std::pow(r.out.data<float>()[i * 32 + j] - mean, 2);
    EXPECT_NEAR(mean, 0.0, 1e-5);
    EXPECT_NEAR(var / 32, 1.0, 1e-3);
  }
}

TEST(Index, ScatterAddIsAdjointOfSelectAndValidatesRange) {
  Tensor table = Tensor::empty({4, 2});
  for (int i = 0; i < 8; ++i) table.data<float>()[i] = static_cast<float>(i);
  Tensor idx = Tensor::empty({3}, tf::DType::Int32);
  const std::int32_t ids[] = {3, 1, 3};
  std::copy(ids, ids + 3, idx.data<std::int32_t>());
  const Tensor picked = tf::ops::index_select(table, idx);
  EXPECT_EQ(picked.data<float>()[0], 6.0f);
  EXPECT_EQ(picked.data<float>()[3], 3.0f);
  const Tensor scattered = tf::ops::scatter_add_rows(Tensor::full({3, 2}, 1.0), idx, 4);
  EXPECT_EQ(scattered.data<float>()[6], 2.0f);
  EXPECT_EQ(scattered.data<float>()[2], 1.0f);
  EXPECT_EQ(scattered.data<float>()[0], 0.0f);
  Tensor bad = Tensor::full({1}, 9, tf::DType::Int32);
  EXPECT_THROW(tf::ops::index_select(table, bad), std::out_of_range);
}

TEST(Random, SeedingIsReproducibleAndPermutationsAreComplete) {
  tf::manual_seed(123);
  const Tensor a = tf::rand({64});
  const Tensor p1 = tf::randperm(100);
  tf::manual_seed(123);
  const Tensor b = tf::rand({64});
  const Tensor p2 = tf::randperm(100);
  for (int i = 0; i < 64; ++i) EXPECT_EQ(a.data<float>()[i], b.data<float>()[i]);
  std::vector<bool> seen(100, false);
  for (int i = 0; i < 100; ++i) {
    EXPECT_EQ(p1.data<std::int32_t>()[i], p2.data<std::int32_t>()[i]);
    seen[static_cast<std::size_t>(p1.data<std::int32_t>()[i])] = true;
  }
  for (bool s : seen) EXPECT_TRUE(s);
}

TEST(Optim, StepsMatchHandComputedUpdates) {
  Tensor p = Tensor::full({2}, 1.0);
  const Tensor g = Tensor::full({2}, 0.5);
  const Tensor buf = Tensor::zeros({2});
  tf::ops::sgd_step(p, g, buf, 0.1f, 0.9f, 0.0f);
  EXPECT_NEAR(p.data<float>()[0], 0.95f, 1e-6);
  tf::ops::sgd_step(p, g, buf, 0.1f, 0.9f, 0.0f);
  EXPECT_NEAR(p.data<float>()[0], 0.95f - 0.1f * (0.9f * 0.5f + 0.5f), 1e-6);

  Tensor q = Tensor::full({1}, 1.0);
  const Tensor m = Tensor::zeros({1});
  const Tensor v = Tensor::zeros({1});
  tf::ops::adamw_step(q, Tensor::full({1}, 2.0), m, v, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f, 1);
  EXPECT_NEAR(q.data<float>()[0], 1.0f * (1 - 0.001f) - 0.01f, 1e-6);
  EXPECT_THROW(tf::ops::adamw_step(q, Tensor::full({1}, 1.0), m, v, 0.01f, 0.9f, 0.999f, 1e-8f, 0.1f, 0), std::invalid_argument);
}
