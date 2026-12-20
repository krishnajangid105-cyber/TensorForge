#pragma once

#include <cstdint>

#include "core/tensor.hpp"
#include "ops/activation.hpp"

namespace tf::ops {

enum class GemmBackend : std::uint8_t { Naive, Tiled, SimdOmp };

// C[m,n] = A[m,k] * B[k,n] for row-major operands with leading dimensions
// lda/ldb/ldc (element units). C is overwritten.
void gemm(GemmBackend backend, std::int64_t m, std::int64_t n, std::int64_t k, const float* a,
          std::int64_t lda, const float* b, std::int64_t ldb, float* c, std::int64_t ldc);

// Work applied to each output tile while it is still in cache, after its last
// K-block: C[i,j] = act(C[i,j] + bias[j]). `bias` (length n) may be null.
struct Epilogue {
  const float* bias = nullptr;
  Activation act = Activation::None;
};

// SIMD/OpenMP GEMM with a fused epilogue; no intermediate tensor is written.
// Element (i, j) of A is a[i * rsa + j * csa] (likewise for B), so transposed
// views need no copy.
void gemm_strided(std::int64_t m, std::int64_t n, std::int64_t k, const float* a, std::int64_t rsa, std::int64_t csa,
                  const float* b, std::int64_t rsb, std::int64_t csb, float* c, std::int64_t ldc,
                  const Epilogue& epilogue);

// Batched matrix product over the trailing two axes with broadcast batch dims.
[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b,
                            GemmBackend backend = GemmBackend::SimdOmp);

}  // namespace tf::ops
