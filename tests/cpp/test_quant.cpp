#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "core/random.hpp"
#include "ops/quant.hpp"

using tf::Tensor;
namespace ops = tf::ops;

namespace {

Tensor random_int8(std::int64_t rows, std::int64_t cols) {
  Tensor t = Tensor::empty({rows, cols}, tf::DType::Int8);
  const Tensor r = tf::randint(-127, 128, {rows * cols});
  for (std::int64_t i = 0; i < rows * cols; ++i) t.data<std::int8_t>()[i] = static_cast<std::int8_t>(r.data<std::int32_t>()[i]);
  return t;
}

}  // namespace

TEST(Quant, Int8MatmulIsExactForAllTileAndVectorRemainders) {
  tf::manual_seed(77);
  for (std::int64_t m : {1, 2, 3, 5, 8}) {
    for (std::int64_t n : {1, 3, 4, 5, 9}) {
      for (std::int64_t k : {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 257}) {
        const Tensor a = random_int8(m, k);
        const Tensor b = random_int8(n, k);
        const Tensor got = ops::int8_matmul_i32(a, b);
        for (std::int64_t i = 0; i < m; ++i) {
          for (std::int64_t j = 0; j < n; ++j) {
            std::int32_t want = 0;
            for (std::int64_t p = 0; p < k; ++p) want += static_cast<std::int32_t>(a.data<std::int8_t>()[i * k + p]) * b.data<std::int8_t>()[j * k + p];
            ASSERT_EQ(got.data<std::int32_t>()[i * n + j], want) << "m=" << m << " n=" << n << " k=" << k;
          }
        }
      }
    }
  }
}

TEST(Quant, ExtremeCodesAccumulateWithoutOverflow) {
  const std::int64_t k = 8192;
  Tensor a = Tensor::full({2, k}, -127, tf::DType::Int8);
  Tensor b = Tensor::full({4, k}, 127, tf::DType::Int8);
  const Tensor got = ops::int8_matmul_i32(a, b);
  for (std::int64_t i = 0; i < 8; ++i) EXPECT_EQ(got.data<std::int32_t>()[i], -127 * 127 * static_cast<std::int32_t>(k));
  EXPECT_THROW(static_cast<void>(ops::int8_matmul_i32(Tensor::zeros({1, 140000}, tf::DType::Int8), Tensor::zeros({1, 140000}, tf::DType::Int8))), std::invalid_argument);
}

TEST(Quant, PerTensorRoundTripStaysWithinHalfAStep) {
  tf::manual_seed(5);
  const Tensor x = tf::randn({13, 29});
  const auto q = ops::quantize_per_tensor(x);
  float amax = 0.0f;
  for (std::int64_t i = 0; i < x.numel(); ++i) amax = std::max(amax, std::abs(x.data<float>()[i]));
  EXPECT_FLOAT_EQ(q.scales.data<float>()[0], amax / 127.0f);
  const Tensor back = ops::dequantize(q.values, q.scales, std::nullopt);
  for (std::int64_t i = 0; i < x.numel(); ++i) {
    EXPECT_LE(std::abs(back.data<float>()[i] - x.data<float>()[i]), q.scales.data<float>()[0] * 0.5f * 1.0001f);
    EXPECT_LE(std::abs(q.values.data<std::int8_t>()[i]), 127);
  }
}

TEST(Quant, PerChannelUsesIndependentScales) {
  Tensor x = Tensor::empty({2, 3});
  const float v[] = {1.0f, -2.0f, 0.5f, 100.0f, -50.0f, 25.0f};
  std::copy(v, v + 6, x.data<float>());
  const auto rows = ops::quantize_per_channel(x, 0);
  EXPECT_FLOAT_EQ(rows.scales.data<float>()[0], 2.0f / 127.0f);
  EXPECT_FLOAT_EQ(rows.scales.data<float>()[1], 100.0f / 127.0f);
  EXPECT_EQ(rows.values.data<std::int8_t>()[1], -127);
  EXPECT_EQ(rows.values.data<std::int8_t>()[3], 127);
  const auto cols = ops::quantize_per_channel(x, -1);
  EXPECT_EQ(cols.scales.numel(), 3);
  EXPECT_FLOAT_EQ(cols.scales.data<float>()[0], 100.0f / 127.0f);
  EXPECT_THROW(static_cast<void>(ops::quantize_per_channel(x, 2)), std::out_of_range);
}

TEST(Quant, RejectsNonFiniteInputsAndHandlesZeros) {
  Tensor bad = Tensor::full({4}, 1.0);
  bad.data<float>()[2] = std::numeric_limits<float>::quiet_NaN();
  EXPECT_THROW(static_cast<void>(ops::quantize_per_tensor(bad)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(ops::quantize_per_channel(bad.reshape({2, 2}), 0)), std::invalid_argument);
  bad.data<float>()[2] = std::numeric_limits<float>::infinity();
  EXPECT_THROW(static_cast<void>(ops::quantize_per_tensor(bad)), std::invalid_argument);
  const auto zeros = ops::quantize_per_tensor(Tensor::zeros({5}));
  EXPECT_EQ(zeros.scales.data<float>()[0], 1.0f);
  for (int i = 0; i < 5; ++i) EXPECT_EQ(zeros.values.data<std::int8_t>()[i], 0);
}

TEST(Quant, QuantizedLinearTracksFloatLinearAndKeepsLeadingShape) {
  tf::manual_seed(13);
  const Tensor x = tf::randn({3, 4, 70});
  const Tensor w = tf::randn({21, 70});
  const Tensor bias = tf::randn({21});
  const auto wq = ops::quantize_per_channel(w, 0);
  const Tensor y = ops::quantized_linear(x, wq.values, wq.scales, bias);
  ASSERT_EQ(y.shape(), (tf::Shape{3, 4, 21}));
  double err = 0.0;
  double mag = 0.0;
  for (std::int64_t r = 0; r < 12; ++r) {
    for (std::int64_t n = 0; n < 21; ++n) {
      double want = bias.data<float>()[n];
      for (std::int64_t k = 0; k < 70; ++k) want += static_cast<double>(x.data<float>()[r * 70 + k]) * w.data<float>()[n * 70 + k];
      err += std::abs(y.data<float>()[r * 21 + n] - want);
      mag += std::abs(want);
    }
  }
  EXPECT_LT(err / mag, 0.03);
}
