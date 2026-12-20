#include "ops/quant.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

// VNNI fuses the int8 multiply-accumulate; it needs an unsigned operand, which
// the |a| / sign(b, a) identity provides (exact because codes lie in [-127, 127]).
#if defined(__AVX2__) && (defined(__AVXVNNI__) || (defined(__AVX512VNNI__) && defined(__AVX512VL__)))
#define TF_INT8_VNNI 1
#endif

namespace tf::ops {

namespace {

constexpr float kQMax = 127.0f;
// 127 * 127 * K must stay below 2^31.
constexpr std::int64_t kMaxInnerDim = 133000;

void require(const Tensor& t, DType dtype, const char* what) {
  if (t.dtype() != dtype) throw std::invalid_argument(std::string(what) + " has the wrong dtype");
}

[[noreturn]] void throw_non_finite() { throw std::invalid_argument("cannot quantize a tensor containing NaN or inf"); }

// std::max silently drops NaN, so finiteness is tracked separately.
float max_abs(const float* p, std::int64_t n) {
  float best = 0.0f;
  int non_finite = 0;
  std::int64_t i = 0;
#if defined(__AVX2__)
  const __m256 sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i exponent = _mm256_set1_epi32(0x7F800000);
  __m256 vmax = _mm256_setzero_ps();
  __m256i bad = _mm256_setzero_si256();
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(p + i);
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, sign_mask));
    // an all-ones exponent field means inf or NaN
    bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exponent), exponent));
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, vmax);
  for (float l : lanes) best = std::max(best, l);
  non_finite = !_mm256_testz_si256(bad, bad);
#endif
  for (; i < n; ++i) {
    best = std::max(best, std::fabs(p[i]));
    non_finite |= !std::isfinite(p[i]);
  }
  if (non_finite != 0) throw_non_finite();
  return best;
}

float scale_from_amax(float amax) { return amax == 0.0f ? 1.0f : amax / kQMax; }

inline std::int8_t quantize_value(float v, float scale) {
  const float q = std::nearbyint(v / scale);
  return static_cast<std::int8_t>(std::min(kQMax, std::max(-kQMax, q)));
}

// Rounds half to even (the default MXCSR mode, same as nearbyint) and clamps to
// [-127, 127]; the vector path is bit-identical to quantize_value.
void quantize_range(const float* x, std::int64_t n, float scale, std::int8_t* out) {
  std::int64_t i = 0;
#if defined(__AVX2__)
  const __m256 vscale = _mm256_set1_ps(scale);
  const __m256i lowest = _mm256_set1_epi8(-127);
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const auto quant8 = [&](const float* src) { return _mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(src), vscale)); };
  for (; i + 32 <= n; i += 32) {
    const __m256i lo = _mm256_packs_epi32(quant8(x + i), quant8(x + i + 8));
    const __m256i hi = _mm256_packs_epi32(quant8(x + i + 16), quant8(x + i + 24));
    __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi), order);
    bytes = _mm256_max_epi8(bytes, lowest);  // saturation can produce -128
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), bytes);
  }
#endif
  for (; i < n; ++i) out[i] = quantize_value(x[i], scale);
}

void quantize_into(const float* x, std::int64_t n, float scale, std::int8_t* out) {
  constexpr std::int64_t kChunk = 1 << 14;
#pragma omp parallel for schedule(static) if (n >= (1 << 17))
  for (std::int64_t begin = 0; begin < n; begin += kChunk) {
    quantize_range(x + begin, std::min(kChunk, n - begin), scale, out + begin);
  }
}

#if defined(__AVX2__)

inline std::int32_t hsum(__m256i v) {
  const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  const __m128i t = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, _MM_SHUFFLE(2, 3, 0, 1))));
}

inline __m256i widen(const std::int8_t* p) {
  return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

#ifdef TF_INT8_VNNI

inline __m256i load32(const std::int8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }

// The final (k mod 32) bytes are copied into zero-padded buffers and processed
// as one more full vector: zeros add nothing, so the result stays exact.
inline __m256i load_tail(const std::int8_t* p, std::int64_t rem) {
#if defined(__AVX512BW__) && defined(__AVX512VL__)
  // Masked-off bytes are not read (no fault) and come back as zero.
  return _mm256_maskz_loadu_epi8(static_cast<__mmask32>((std::uint64_t{1} << rem) - 1), p);
#else
  alignas(32) std::int8_t buffer[32] = {};
  std::memcpy(buffer, p, static_cast<std::size_t>(rem));
  return load32(buffer);
#endif
}

inline __m256i dp(__m256i acc, __m256i x, __m256i w) {
  return _mm256_dpbusd_epi32(acc, _mm256_abs_epi8(x), _mm256_sign_epi8(w, x));
}

std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::int64_t k) {
  __m256i acc = _mm256_setzero_si256();
  std::int64_t p = 0;
  for (; p + 32 <= k; p += 32) acc = dp(acc, load32(a + p), load32(b + p));
  if (p < k) acc = dp(acc, load_tail(a + p, k - p), load_tail(b + p, k - p));
  return hsum(acc);
}

void dot_2x4(const std::int8_t* a0, const std::int8_t* a1, const std::int8_t* const w[4], std::int64_t k,
             std::int32_t out[2][4]) {
  __m256i acc[2][4];
  for (auto& row : acc)
    for (auto& v : row) v = _mm256_setzero_si256();
  std::int64_t p = 0;
  for (; p + 32 <= k; p += 32) {
    const __m256i x0 = load32(a0 + p);
    const __m256i x1 = load32(a1 + p);
    const __m256i abs0 = _mm256_abs_epi8(x0);
    const __m256i abs1 = _mm256_abs_epi8(x1);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      const __m256i wv = load32(w[j] + p);
      acc[0][j] = _mm256_dpbusd_epi32(acc[0][j], abs0, _mm256_sign_epi8(wv, x0));
      acc[1][j] = _mm256_dpbusd_epi32(acc[1][j], abs1, _mm256_sign_epi8(wv, x1));
    }
  }
  if (p < k) {
    const __m256i x0 = load_tail(a0 + p, k - p);
    const __m256i x1 = load_tail(a1 + p, k - p);
    for (int j = 0; j < 4; ++j) {
      const __m256i wv = load_tail(w[j] + p, k - p);
      acc[0][j] = dp(acc[0][j], x0, wv);
      acc[1][j] = dp(acc[1][j], x1, wv);
    }
  }
  for (int j = 0; j < 4; ++j) {
    out[0][j] = hsum(acc[0][j]);
    out[1][j] = hsum(acc[1][j]);
  }
}

#else

// Products of two int8 values fit an int16 and madd sums adjacent pairs into
// int32, so no intermediate can overflow.
std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::int64_t k) {
  __m256i acc = _mm256_setzero_si256();
  std::int64_t p = 0;
  for (; p + 16 <= k; p += 16) acc = _mm256_add_epi32(acc, _mm256_madd_epi16(widen(a + p), widen(b + p)));
  std::int32_t total = hsum(acc);
  for (; p < k; ++p) total += static_cast<std::int32_t>(a[p]) * b[p];
  return total;
}

// Two activation rows against four weight rows, sharing every widened load.
void dot_2x4(const std::int8_t* a0, const std::int8_t* a1, const std::int8_t* const w[4], std::int64_t k,
             std::int32_t out[2][4]) {
  __m256i acc[2][4];
  for (auto& row : acc)
    for (auto& v : row) v = _mm256_setzero_si256();
  std::int64_t p = 0;
  for (; p + 16 <= k; p += 16) {
    const __m256i x0 = widen(a0 + p);
    const __m256i x1 = widen(a1 + p);
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
      const __m256i wv = widen(w[j] + p);
      acc[0][j] = _mm256_add_epi32(acc[0][j], _mm256_madd_epi16(x0, wv));
      acc[1][j] = _mm256_add_epi32(acc[1][j], _mm256_madd_epi16(x1, wv));
    }
  }
  for (int j = 0; j < 4; ++j) {
    out[0][j] = hsum(acc[0][j]);
    out[1][j] = hsum(acc[1][j]);
    for (std::int64_t q = p; q < k; ++q) {
      out[0][j] += static_cast<std::int32_t>(a0[q]) * w[j][q];
      out[1][j] += static_cast<std::int32_t>(a1[q]) * w[j][q];
    }
  }
}

#endif  // TF_INT8_VNNI

#else

std::int32_t dot_i8(const std::int8_t* a, const std::int8_t* b, std::int64_t k) {
  std::int32_t total = 0;
  for (std::int64_t p = 0; p < k; ++p) total += static_cast<std::int32_t>(a[p]) * b[p];
  return total;
}

void dot_2x4(const std::int8_t* a0, const std::int8_t* a1, const std::int8_t* const w[4], std::int64_t k,
             std::int32_t out[2][4]) {
  for (int j = 0; j < 4; ++j) {
    out[0][j] = dot_i8(a0, w[j], k);
    out[1][j] = dot_i8(a1, w[j], k);
  }
}

#endif

// Computes every int32 dot product and hands it to store(i, j, acc).
template <class Store>
void int8_gemm(std::int64_t m, std::int64_t n, std::int64_t k, const std::int8_t* a, const std::int8_t* bt,
               Store&& store) {
#pragma omp parallel for schedule(static) if (m * n * k >= (1 << 21))
  for (std::int64_t i0 = 0; i0 < m; i0 += 2) {
    const std::int64_t rows = std::min<std::int64_t>(2, m - i0);
    for (std::int64_t j0 = 0; j0 < n; j0 += 4) {
      const std::int64_t cols = std::min<std::int64_t>(4, n - j0);
      if (rows == 2 && cols == 4) {
        const std::int8_t* w[4] = {bt + j0 * k, bt + (j0 + 1) * k, bt + (j0 + 2) * k, bt + (j0 + 3) * k};
        std::int32_t acc[2][4];
        dot_2x4(a + i0 * k, a + (i0 + 1) * k, w, k, acc);
        for (int r = 0; r < 2; ++r)
          for (int c = 0; c < 4; ++c) store(i0 + r, j0 + c, acc[r][c]);
      } else {
        for (std::int64_t r = 0; r < rows; ++r)
          for (std::int64_t c = 0; c < cols; ++c) store(i0 + r, j0 + c, dot_i8(a + (i0 + r) * k, bt + (j0 + c) * k, k));
      }
    }
  }
}

void check_matrices(const Tensor& a, const Tensor& b_t) {
  require(a, DType::Int8, "left operand");
  require(b_t, DType::Int8, "right operand");
  if (a.ndim() != 2 || b_t.ndim() != 2 || a.size(1) != b_t.size(1)) {
    throw std::invalid_argument("int8 matmul expects a [M, K] and b_t [N, K]");
  }
  if (a.size(1) > kMaxInnerDim) throw std::invalid_argument("inner dimension too large for int32 accumulation");
}

}  // namespace

Quantized quantize_per_tensor(const Tensor& x) {
  require(x, DType::Float32, "input");
  const Tensor xc = x.contiguous();
  const float scale = scale_from_amax(max_abs(xc.data<float>(), xc.numel()));
  Quantized q{Tensor::empty(x.shape(), DType::Int8), Tensor::full({1}, scale)};
  quantize_into(xc.data<float>(), xc.numel(), scale, q.values.data<std::int8_t>());
  return q;
}

Quantized quantize_per_channel(const Tensor& x, std::int64_t axis) {
  require(x, DType::Float32, "input");
  const std::int64_t nd = x.ndim();
  if (axis < -nd || axis >= nd) throw std::out_of_range("quantization axis out of range");
  if (axis < 0) axis += nd;
  const Tensor xc = x.contiguous();
  const std::int64_t channels = x.size(axis);
  std::int64_t inner = 1;
  for (std::int64_t d = axis + 1; d < nd; ++d) inner *= x.size(d);
  const std::int64_t outer = channels == 0 ? 0 : x.numel() / (channels * inner);

  Quantized q{Tensor::empty(x.shape(), DType::Int8), Tensor::empty({channels})};
  const float* px = xc.data<float>();
  std::int8_t* pq = q.values.data<std::int8_t>();
  float* ps = q.scales.data<float>();
  for (std::int64_t c = 0; c < channels; ++c) {
    float amax = 0.0f;
    for (std::int64_t o = 0; o < outer; ++o) {
      const float* row = px + (o * channels + c) * inner;
      for (std::int64_t i = 0; i < inner; ++i) {
        if (!std::isfinite(row[i])) throw_non_finite();
        amax = std::max(amax, std::fabs(row[i]));
      }
    }
    ps[c] = scale_from_amax(amax);
    for (std::int64_t o = 0; o < outer; ++o) {
      const std::int64_t base = (o * channels + c) * inner;
      for (std::int64_t i = 0; i < inner; ++i) pq[base + i] = quantize_value(px[base + i], ps[c]);
    }
  }
  return q;
}

Tensor dequantize(const Tensor& q, const Tensor& scales, std::optional<std::int64_t> axis) {
  require(q, DType::Int8, "quantized tensor");
  require(scales, DType::Float32, "scales");
  const Tensor qc = q.contiguous();
  const Tensor sc = scales.contiguous();
  Tensor out = Tensor::empty(q.shape());
  const std::int8_t* pq = qc.data<std::int8_t>();
  const float* ps = sc.data<float>();
  float* po = out.data<float>();
  if (!axis) {
    if (scales.numel() != 1) throw std::invalid_argument("per-tensor dequantization needs a single scale");
    for (std::int64_t i = 0; i < q.numel(); ++i) po[i] = static_cast<float>(pq[i]) * ps[0];
    return out;
  }
  const std::int64_t nd = q.ndim();
  std::int64_t a = *axis < 0 ? *axis + nd : *axis;
  if (a < 0 || a >= nd) throw std::out_of_range("quantization axis out of range");
  const std::int64_t channels = q.size(a);
  if (scales.numel() != channels) throw std::invalid_argument("one scale per channel is required");
  std::int64_t inner = 1;
  for (std::int64_t d = a + 1; d < nd; ++d) inner *= q.size(d);
  for (std::int64_t i = 0; i < q.numel(); ++i) po[i] = static_cast<float>(pq[i]) * ps[(i / inner) % channels];
  return out;
}

Tensor int8_matmul_i32(const Tensor& a, const Tensor& b_t) {
  check_matrices(a, b_t);
  const Tensor ac = a.contiguous();
  const Tensor bc = b_t.contiguous();
  const std::int64_t m = a.size(0);
  const std::int64_t n = b_t.size(0);
  Tensor out = Tensor::empty({m, n}, DType::Int32);
  std::int32_t* po = out.data<std::int32_t>();
  int8_gemm(m, n, a.size(1), ac.data<std::int8_t>(), bc.data<std::int8_t>(),
            [po, n](std::int64_t i, std::int64_t j, std::int32_t acc) { po[i * n + j] = acc; });
  return out;
}

Tensor qmatmul(const Tensor& a, float a_scale, const Tensor& b_t, const Tensor& b_scale, const Tensor& bias) {
  check_matrices(a, b_t);
  const std::int64_t m = a.size(0);
  const std::int64_t n = b_t.size(0);
  require(b_scale, DType::Float32, "weight scales");
  if (b_scale.numel() != 1 && b_scale.numel() != n) {
    throw std::invalid_argument("weight scales must have one entry or one per output column");
  }
  Tensor bias_c;
  if (bias.defined()) {
    require(bias, DType::Float32, "bias");
    if (bias.numel() != n) throw std::invalid_argument("bias must have one element per output column");
    bias_c = bias.contiguous();
  }
  const Tensor ac = a.contiguous();
  const Tensor bc = b_t.contiguous();
  const Tensor sc = b_scale.contiguous();
  const float* ps = sc.data<float>();
  const float* pb = bias_c.defined() ? bias_c.data<float>() : nullptr;
  const bool per_channel = b_scale.numel() != 1;

  Tensor out = Tensor::empty({m, n});
  float* po = out.data<float>();
  int8_gemm(m, n, a.size(1), ac.data<std::int8_t>(), bc.data<std::int8_t>(),
            [=](std::int64_t i, std::int64_t j, std::int32_t acc) {
              const float scale = a_scale * (per_channel ? ps[j] : ps[0]);
              po[i * n + j] = static_cast<float>(acc) * scale + (pb != nullptr ? pb[j] : 0.0f);
            });
  return out;
}

Tensor quantized_linear(const Tensor& x, const Tensor& wq, const Tensor& w_scale, const Tensor& bias) {
  require(x, DType::Float32, "input");
  if (x.ndim() < 1 || wq.ndim() != 2 || x.size(-1) != wq.size(1)) {
    throw std::invalid_argument("quantized_linear expects x [..., K] and wq [N, K]");
  }
  const std::int64_t k = wq.size(1);
  const std::int64_t rows = k == 0 ? 0 : x.numel() / k;
  const Quantized xq = quantize_per_tensor(x.reshape({rows, k}));
  Tensor out = qmatmul(xq.values, xq.scales.data<float>()[0], wq, w_scale, bias);
  Shape shape(x.shape().begin(), x.shape().end() - 1);
  shape.push_back(wq.size(0));
  return out.view(shape);
}

}  // namespace tf::ops
