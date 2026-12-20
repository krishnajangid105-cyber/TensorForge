#include "ops/gemm.hpp"

#include <omp.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace tf::ops {

namespace {

void gemm_naive(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t lda,
                const float* b, std::int64_t ldb, float* c, std::int64_t ldc) {
  for (std::int64_t i = 0; i < m; ++i) {
    for (std::int64_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (std::int64_t p = 0; p < k; ++p) acc += a[i * lda + p] * b[p * ldb + j];
      c[i * ldc + j] = acc;
    }
  }
}

constexpr std::int64_t kTileM = 64;
constexpr std::int64_t kTileN = 64;
constexpr std::int64_t kTileK = 64;

void zero_matrix(std::int64_t m, std::int64_t n, float* c, std::int64_t ldc) {
  for (std::int64_t i = 0; i < m; ++i) std::memset(c + i * ldc, 0, static_cast<std::size_t>(n) * sizeof(float));
}

// Cache-blocked i-k-j ordering: the innermost loop streams contiguous rows of B
// and C so the compiler can vectorize it.
void gemm_tiled(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t lda,
                const float* b, std::int64_t ldb, float* c, std::int64_t ldc) {
  zero_matrix(m, n, c, ldc);
  for (std::int64_t ii = 0; ii < m; ii += kTileM) {
    const std::int64_t i_end = std::min(ii + kTileM, m);
    for (std::int64_t kk = 0; kk < k; kk += kTileK) {
      const std::int64_t k_end = std::min(kk + kTileK, k);
      for (std::int64_t jj = 0; jj < n; jj += kTileN) {
        const std::int64_t j_end = std::min(jj + kTileN, n);
        for (std::int64_t i = ii; i < i_end; ++i) {
          float* __restrict crow = c + i * ldc;
          for (std::int64_t p = kk; p < k_end; ++p) {
            const float av = a[i * lda + p];
            const float* __restrict brow = b + p * ldb;
#pragma omp simd
            for (std::int64_t j = jj; j < j_end; ++j) crow[j] += av * brow[j];
          }
        }
      }
    }
  }
}

constexpr std::int64_t kMR = 6;
constexpr std::int64_t kNR = 16;
constexpr std::int64_t kMC = 96;
constexpr std::int64_t kKC = 256;
constexpr std::int64_t kNC = 512;
constexpr std::int64_t kParallelWork = std::int64_t{1} << 18;

static_assert(kMC % kMR == 0 && kNC % kNR == 0);

// Packed layouts: A panels are kMR rows interleaved per k, B panels are kNR
// columns contiguous per k. Edge panels are zero padded so the microkernel
// never needs a remainder path. Packed buffers come from std::vector and are
// read with unaligned loads.
// Element (i, j) of an operand lives at ptr[i * rs + j * cs], so transposed and
// otherwise strided views are packed in place without a prior copy.
void pack_a(const float* a, std::int64_t rsa, std::int64_t csa, std::int64_t rows, std::int64_t kc, float* out) {
  for (std::int64_t p = 0; p < kc; ++p) {
    for (std::int64_t r = 0; r < kMR; ++r) out[p * kMR + r] = r < rows ? a[r * rsa + p * csa] : 0.0f;
  }
}

void pack_b(const float* b, std::int64_t rsb, std::int64_t csb, std::int64_t cols, std::int64_t kc, float* out) {
  for (std::int64_t p = 0; p < kc; ++p) {
    const float* src = b + p * rsb;
    float* dst = out + p * kNR;
    std::int64_t j = 0;
    if (csb == 1) {
      for (; j < cols; ++j) dst[j] = src[j];
    } else {
      for (; j < cols; ++j) dst[j] = src[j * csb];
    }
    for (; j < kNR; ++j) dst[j] = 0.0f;
  }
}

#if defined(__AVX2__) && defined(__FMA__)

void micro_kernel(std::int64_t kc, const float* a, const float* b, float* c, std::int64_t ldc,
                  bool accumulate) {
  __m256 acc[kMR][2];
  for (std::int64_t r = 0; r < kMR; ++r) {
    acc[r][0] = _mm256_setzero_ps();
    acc[r][1] = _mm256_setzero_ps();
  }
  for (std::int64_t p = 0; p < kc; ++p) {
    const __m256 b0 = _mm256_loadu_ps(b);
    const __m256 b1 = _mm256_loadu_ps(b + 8);
#pragma GCC unroll 6
    for (std::int64_t r = 0; r < kMR; ++r) {
      const __m256 av = _mm256_broadcast_ss(a + r);
      acc[r][0] = _mm256_fmadd_ps(av, b0, acc[r][0]);
      acc[r][1] = _mm256_fmadd_ps(av, b1, acc[r][1]);
    }
    a += kMR;
    b += kNR;
  }
  for (std::int64_t r = 0; r < kMR; ++r) {
    float* row = c + r * ldc;
    if (accumulate) {
      acc[r][0] = _mm256_add_ps(acc[r][0], _mm256_loadu_ps(row));
      acc[r][1] = _mm256_add_ps(acc[r][1], _mm256_loadu_ps(row + 8));
    }
    _mm256_storeu_ps(row, acc[r][0]);
    _mm256_storeu_ps(row + 8, acc[r][1]);
  }
}

#else

void micro_kernel(std::int64_t kc, const float* a, const float* b, float* c, std::int64_t ldc,
                  bool accumulate) {
  float acc[kMR][kNR] = {};
  for (std::int64_t p = 0; p < kc; ++p) {
    for (std::int64_t r = 0; r < kMR; ++r) {
      const float av = a[p * kMR + r];
      for (std::int64_t j = 0; j < kNR; ++j) acc[r][j] += av * b[p * kNR + j];
    }
  }
  for (std::int64_t r = 0; r < kMR; ++r) {
    for (std::int64_t j = 0; j < kNR; ++j) {
      c[r * ldc + j] = accumulate ? c[r * ldc + j] + acc[r][j] : acc[r][j];
    }
  }
}

#endif

void apply_epilogue(float* c, std::int64_t ldc, std::int64_t rows, std::int64_t cols, const float* bias,
                    Activation act) {
  for (std::int64_t r = 0; r < rows; ++r) {
    float* row = c + r * ldc;
    if (bias != nullptr) {
#pragma omp simd
      for (std::int64_t j = 0; j < cols; ++j) row[j] += bias[j];
    }
    activate_inplace(act, row, cols);
  }
}

constexpr std::int64_t kSmallM = 8;
constexpr std::int64_t kSmallColumns = 512;

// Skinny products (batch-1 inference, decoding steps) would spend as long
// packing B as multiplying, so B is streamed once, unpacked. Requires either
// contiguous B rows, or contiguous B columns together with contiguous A rows.
bool small_m_supported(std::int64_t m, std::int64_t csa, std::int64_t rsb, std::int64_t csb) {
  return m <= kSmallM && (csb == 1 || (rsb == 1 && csa == 1));
}

void gemm_small_m(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t rsa, std::int64_t csa,
                  const float* b, std::int64_t rsb, std::int64_t csb, float* c, std::int64_t ldc,
                  const Epilogue& epilogue) {
  const bool parallel = m * n * k >= kParallelWork;
  if (csb == 1) {
    const std::int64_t blocks = (n + kSmallColumns - 1) / kSmallColumns;
#pragma omp parallel for schedule(static) if (parallel)
    for (std::int64_t jb = 0; jb < blocks; ++jb) {
      const std::int64_t j0 = jb * kSmallColumns;
      const std::int64_t width = std::min(kSmallColumns, n - j0);
      for (std::int64_t i = 0; i < m; ++i) std::memset(c + i * ldc + j0, 0, static_cast<std::size_t>(width) * sizeof(float));
      for (std::int64_t p = 0; p < k; ++p) {
        const float* __restrict brow = b + p * rsb + j0;
        for (std::int64_t i = 0; i < m; ++i) {
          const float av = a[i * rsa + p * csa];
          float* __restrict crow = c + i * ldc + j0;
#pragma omp simd
          for (std::int64_t j = 0; j < width; ++j) crow[j] += av * brow[j];
        }
      }
      for (std::int64_t i = 0; i < m; ++i) {
        apply_epilogue(c + i * ldc + j0, ldc, 1, width, epilogue.bias != nullptr ? epilogue.bias + j0 : nullptr, epilogue.act);
      }
    }
    return;
  }
#pragma omp parallel for schedule(static) if (parallel)
  for (std::int64_t j = 0; j < n; ++j) {
    const float* __restrict bcol = b + j * csb;
    for (std::int64_t i = 0; i < m; ++i) {
      const float* __restrict arow = a + i * rsa;
      float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
      for (std::int64_t p = 0; p < k; ++p) acc += arow[p] * bcol[p];
      c[i * ldc + j] = acc;
    }
  }
  for (std::int64_t i = 0; i < m; ++i) apply_epilogue(c + i * ldc, ldc, 1, n, epilogue.bias, epilogue.act);
}

void gemm_simd_omp(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t rsa, std::int64_t csa,
                   const float* b, std::int64_t rsb, std::int64_t csb, float* c, std::int64_t ldc,
                   const Epilogue& epilogue) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    zero_matrix(m, n, c, ldc);
    apply_epilogue(c, ldc, m, n, epilogue.bias, epilogue.act);
    return;
  }
  if (small_m_supported(m, csa, rsb, csb)) {
    gemm_small_m(m, n, k, a, rsa, csa, b, rsb, csb, c, ldc, epilogue);
    return;
  }
  std::vector<float> b_pack(static_cast<std::size_t>(kKC * kNC));
  const std::int64_t m_blocks = (m + kMC - 1) / kMC;
  const bool parallel = m * n * k >= kParallelWork;

#pragma omp parallel if (parallel)
  {
    std::vector<float> a_pack(static_cast<std::size_t>(kMC * kKC));
    for (std::int64_t jc = 0; jc < n; jc += kNC) {
      const std::int64_t nc = std::min(kNC, n - jc);
      const std::int64_t n_panels = (nc + kNR - 1) / kNR;
      for (std::int64_t pc = 0; pc < k; pc += kKC) {
        const std::int64_t kc = std::min(kKC, k - pc);
        const bool accumulate = pc != 0;
        const bool last_k = pc + kc >= k;

#pragma omp for schedule(static)
        for (std::int64_t jp = 0; jp < n_panels; ++jp) {
          const std::int64_t cols = std::min(kNR, nc - jp * kNR);
          pack_b(b + pc * rsb + (jc + jp * kNR) * csb, rsb, csb, cols, kc, b_pack.data() + jp * kc * kNR);
        }

#pragma omp for schedule(static)
        for (std::int64_t mb = 0; mb < m_blocks; ++mb) {
          const std::int64_t ic = mb * kMC;
          const std::int64_t mc = std::min(kMC, m - ic);
          const std::int64_t m_panels = (mc + kMR - 1) / kMR;
          for (std::int64_t ip = 0; ip < m_panels; ++ip) {
            const std::int64_t rows = std::min(kMR, mc - ip * kMR);
            pack_a(a + (ic + ip * kMR) * rsa + pc * csa, rsa, csa, rows, kc, a_pack.data() + ip * kc * kMR);
          }
          for (std::int64_t jp = 0; jp < n_panels; ++jp) {
            const std::int64_t cols = std::min(kNR, nc - jp * kNR);
            const float* bp = b_pack.data() + jp * kc * kNR;
            for (std::int64_t ip = 0; ip < m_panels; ++ip) {
              const std::int64_t rows = std::min(kMR, mc - ip * kMR);
              const float* ap = a_pack.data() + ip * kc * kMR;
              float* cp = c + (ic + ip * kMR) * ldc + jc + jp * kNR;
              if (rows == kMR && cols == kNR) {
                micro_kernel(kc, ap, bp, cp, ldc, accumulate);
              } else {
                float tile[kMR * kNR];
                micro_kernel(kc, ap, bp, tile, kNR, false);
                for (std::int64_t r = 0; r < rows; ++r) {
                  for (std::int64_t j = 0; j < cols; ++j) {
                    cp[r * ldc + j] = accumulate ? cp[r * ldc + j] + tile[r * kNR + j] : tile[r * kNR + j];
                  }
                }
              }
              if (last_k) {
                apply_epilogue(cp, ldc, rows, cols, epilogue.bias != nullptr ? epilogue.bias + jc + jp * kNR : nullptr,
                               epilogue.act);
              }
            }
          }
        }
      }
    }
  }
}

Tensor unit_stride_rows(const Tensor& t) {
  return (t.strides().back() == 1 || t.shape().back() == 1) ? t : t.clone();
}

}  // namespace

void gemm(GemmBackend backend, std::int64_t m, std::int64_t n, std::int64_t k, const float* a,
          std::int64_t lda, const float* b, std::int64_t ldb, float* c, std::int64_t ldc) {
  switch (backend) {
    case GemmBackend::Naive:
      return gemm_naive(m, n, k, a, lda, b, ldb, c, ldc);
    case GemmBackend::Tiled:
      return gemm_tiled(m, n, k, a, lda, b, ldb, c, ldc);
    case GemmBackend::SimdOmp:
      return gemm_simd_omp(m, n, k, a, lda, 1, b, ldb, 1, c, ldc, Epilogue{});
  }
  throw std::invalid_argument("unknown GEMM backend");
}

void gemm_strided(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t rsa, std::int64_t csa,
                  const float* b, std::int64_t rsb, std::int64_t csb, float* c, std::int64_t ldc,
                  const Epilogue& epilogue) {
  gemm_simd_omp(m, n, k, a, rsa, csa, b, rsb, csb, c, ldc, epilogue);
}

Tensor matmul(const Tensor& a, const Tensor& b, GemmBackend backend) {
  if (a.dtype() != DType::Float32 || b.dtype() != DType::Float32) {
    throw std::invalid_argument("matmul requires float32 tensors");
  }
  if (a.ndim() < 2 || b.ndim() < 2) throw std::invalid_argument("matmul requires at least 2-D tensors");
  const std::int64_t m = a.size(-2);
  const std::int64_t k = a.size(-1);
  const std::int64_t n = b.size(-1);
  if (b.size(-2) != k) throw std::invalid_argument("matmul inner dimensions do not match");

  const Shape batch_a(a.shape().begin(), a.shape().end() - 2);
  const Shape batch_b(b.shape().begin(), b.shape().end() - 2);
  Shape batch = broadcast_shapes(batch_a, batch_b);
  Shape a_full = batch;
  a_full.insert(a_full.end(), {m, k});
  Shape b_full = batch;
  b_full.insert(b_full.end(), {k, n});
  Shape out_shape = batch;
  out_shape.insert(out_shape.end(), {m, n});

  const bool in_place = backend == GemmBackend::SimdOmp;
  const Tensor ea = (in_place ? a : unit_stride_rows(a)).expand(a_full);
  const Tensor eb = (in_place ? b : unit_stride_rows(b)).expand(b_full);
  Tensor out = Tensor::empty(out_shape);

  const auto nb = static_cast<std::int64_t>(batch.size());
  const auto row_stride = [nb](const Tensor& t) { return t.strides()[static_cast<std::size_t>(nb)]; };
  const auto col_stride = [nb](const Tensor& t) { return t.strides()[static_cast<std::size_t>(nb) + 1]; };
  const std::int64_t lda = row_stride(ea);
  const std::int64_t ldb = row_stride(eb);
  const float* pa = ea.data<float>();
  const float* pb = eb.data<float>();
  float* po = out.data<float>();

  std::vector<std::int64_t> index(batch.size(), 0);
  std::int64_t off_a = 0;
  std::int64_t off_b = 0;
  const std::int64_t count = numel_of(batch);
  for (std::int64_t i = 0; i < count; ++i) {
    if (in_place) {
      gemm_strided(m, n, k, pa + off_a, lda, col_stride(ea), pb + off_b, ldb, col_stride(eb), po + i * m * n, n, Epilogue{});
    } else {
      gemm(backend, m, n, k, pa + off_a, lda, pb + off_b, ldb, po + i * m * n, n);
    }
    for (std::int64_t d = nb - 1; d >= 0; --d) {
      const auto ud = static_cast<std::size_t>(d);
      ++index[ud];
      off_a += ea.strides()[ud];
      off_b += eb.strides()[ud];
      if (index[ud] < batch[ud]) break;
      off_a -= ea.strides()[ud] * batch[ud];
      off_b -= eb.strides()[ud] * batch[ud];
      index[ud] = 0;
    }
  }
  return out;
}

}  // namespace tf::ops
