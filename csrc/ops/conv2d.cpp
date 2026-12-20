#include "ops/conv2d.hpp"

#include <omp.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ops/gemm.hpp"

namespace tf::ops {

namespace {

void require_float4d(const Tensor& t, const char* what) {
  if (t.dtype() != DType::Float32 || t.ndim() != 4) {
    throw std::invalid_argument(std::string(what) + " must be a 4-D float32 tensor");
  }
}

// Output columns [lo, hi) whose input column ow*stride - pad + k lies in [0, w).
void valid_columns(const ConvGeometry& g, std::int64_t k, std::int64_t& lo, std::int64_t& hi) {
  lo = g.pad - k > 0 ? (g.pad - k + g.stride - 1) / g.stride : 0;
  const std::int64_t last = g.w - 1 + g.pad - k;
  hi = last < 0 ? 0 : std::min(g.ow, last / g.stride + 1);
  hi = std::max(hi, lo);
}

template <bool kScatter>
void unfold(const ConvGeometry& g, float* image, float* cols) {
  const std::int64_t area = g.out_area();
  for (std::int64_t c = 0; c < g.c; ++c) {
    for (std::int64_t ky = 0; ky < g.kh; ++ky) {
      for (std::int64_t kx = 0; kx < g.kw; ++kx) {
        float* col_row = cols + ((c * g.kh + ky) * g.kw + kx) * area;
        std::int64_t lo = 0;
        std::int64_t hi = 0;
        valid_columns(g, kx, lo, hi);
        for (std::int64_t oy = 0; oy < g.oh; ++oy) {
          const std::int64_t iy = oy * g.stride - g.pad + ky;
          float* dst = col_row + oy * g.ow;
          if (iy < 0 || iy >= g.h) {
            if constexpr (!kScatter) std::memset(dst, 0, static_cast<std::size_t>(g.ow) * sizeof(float));
            continue;
          }
          float* src = image + (c * g.h + iy) * g.w - g.pad + kx;
          if constexpr (kScatter) {
            for (std::int64_t ox = lo; ox < hi; ++ox) src[ox * g.stride] += dst[ox];
          } else {
            if (lo > 0) std::memset(dst, 0, static_cast<std::size_t>(lo) * sizeof(float));
            for (std::int64_t ox = lo; ox < hi; ++ox) dst[ox] = src[ox * g.stride];
            if (hi < g.ow) std::memset(dst + hi, 0, static_cast<std::size_t>(g.ow - hi) * sizeof(float));
          }
        }
      }
    }
  }
}

void transpose_matrix(const float* src, std::int64_t rows, std::int64_t cols, float* dst) {
  constexpr std::int64_t kBlock = 32;
  for (std::int64_t i0 = 0; i0 < rows; i0 += kBlock) {
    for (std::int64_t j0 = 0; j0 < cols; j0 += kBlock) {
      const std::int64_t i1 = std::min(i0 + kBlock, rows);
      const std::int64_t j1 = std::min(j0 + kBlock, cols);
      for (std::int64_t i = i0; i < i1; ++i) {
        for (std::int64_t j = j0; j < j1; ++j) dst[j * rows + i] = src[i * cols + j];
      }
    }
  }
}

// Images are independent, so with at least one image per thread they run in
// parallel (each GEMM then runs single-threaded); otherwise the GEMM itself
// is the parallel unit.
bool parallel_over_batch(std::int64_t n) { return n > 1 && n >= omp_get_max_threads() && omp_get_max_threads() > 1; }

}  // namespace

ConvGeometry conv_geometry(const Shape& input, const Shape& weight, std::int64_t stride, std::int64_t pad) {
  if (input.size() != 4 || weight.size() != 4) throw std::invalid_argument("conv2d expects 4-D input and weight");
  if (input[1] != weight[1]) throw std::invalid_argument("conv2d channel mismatch between input and weight");
  if (stride < 1 || pad < 0) throw std::invalid_argument("conv2d requires stride >= 1 and padding >= 0");
  ConvGeometry g{input[0], input[1], input[2], input[3], weight[0], weight[2], weight[3], stride, pad, 0, 0};
  if (g.h + 2 * pad < g.kh || g.w + 2 * pad < g.kw) throw std::invalid_argument("conv2d kernel larger than padded input");
  g.oh = (g.h + 2 * pad - g.kh) / stride + 1;
  g.ow = (g.w + 2 * pad - g.kw) / stride + 1;
  return g;
}

void im2col(const float* image, const ConvGeometry& g, float* cols) {
  unfold<false>(g, const_cast<float*>(image), cols);
}

void col2im(const float* cols, const ConvGeometry& g, float* image) {
  unfold<true>(g, image, const_cast<float*>(cols));
}

Tensor conv2d(const Tensor& x, const Tensor& weight, std::int64_t stride, std::int64_t pad) {
  require_float4d(x, "input");
  require_float4d(weight, "weight");
  const ConvGeometry g = conv_geometry(x.shape(), weight.shape(), stride, pad);
  const Tensor xc = x.contiguous();
  const Tensor wc = weight.contiguous();
  Tensor out = Tensor::empty({g.n, g.o, g.oh, g.ow});
  const std::int64_t patch = g.patch();
  const std::int64_t area = g.out_area();
  const float* px = xc.data<float>();
  const float* pw = wc.data<float>();
  float* po = out.data<float>();

#pragma omp parallel if (parallel_over_batch(g.n))
  {
    std::vector<float> cols(static_cast<std::size_t>(patch * area));
#pragma omp for schedule(static)
    for (std::int64_t i = 0; i < g.n; ++i) {
      im2col(px + i * g.c * g.h * g.w, g, cols.data());
      gemm(GemmBackend::SimdOmp, g.o, area, patch, pw, patch, cols.data(), area, po + i * g.o * area, area);
    }
  }
  return out;
}

Tensor conv2d_backward_input(const Tensor& grad, const Tensor& weight, const Shape& input_shape, std::int64_t stride,
                             std::int64_t pad) {
  const ConvGeometry g = conv_geometry(input_shape, weight.shape(), stride, pad);
  const Tensor gc = grad.contiguous();
  const Tensor wc = weight.contiguous();
  const std::int64_t patch = g.patch();
  const std::int64_t area = g.out_area();

  std::vector<float> weight_t(static_cast<std::size_t>(patch * g.o));
  transpose_matrix(wc.data<float>(), g.o, patch, weight_t.data());

  Tensor dx = Tensor::zeros(input_shape);
  const float* pg = gc.data<float>();
  float* pdx = dx.data<float>();
#pragma omp parallel if (parallel_over_batch(g.n))
  {
    std::vector<float> cols(static_cast<std::size_t>(patch * area));
#pragma omp for schedule(static)
    for (std::int64_t i = 0; i < g.n; ++i) {
      gemm(GemmBackend::SimdOmp, patch, area, g.o, weight_t.data(), g.o, pg + i * g.o * area, area, cols.data(), area);
      col2im(cols.data(), g, pdx + i * g.c * g.h * g.w);
    }
  }
  return dx;
}

Tensor conv2d_backward_weight(const Tensor& grad, const Tensor& x, const Shape& weight_shape, std::int64_t stride,
                              std::int64_t pad) {
  const ConvGeometry g = conv_geometry(x.shape(), weight_shape, stride, pad);
  const Tensor gc = grad.contiguous();
  const Tensor xc = x.contiguous();
  const std::int64_t patch = g.patch();
  const std::int64_t area = g.out_area();

  Tensor dw = Tensor::zeros(weight_shape);
  std::vector<float> cols(static_cast<std::size_t>(patch * area));
  std::vector<float> cols_t(cols.size());
  std::vector<float> partial(static_cast<std::size_t>(g.o * patch));
  const float* pg = gc.data<float>();
  const float* px = xc.data<float>();
  float* pdw = dw.data<float>();
  for (std::int64_t i = 0; i < g.n; ++i) {
    im2col(px + i * g.c * g.h * g.w, g, cols.data());
    transpose_matrix(cols.data(), patch, area, cols_t.data());
    gemm(GemmBackend::SimdOmp, g.o, patch, area, pg + i * g.o * area, area, cols_t.data(), patch, partial.data(), patch);
    for (std::size_t j = 0; j < partial.size(); ++j) pdw[j] += partial[j];
  }
  return dw;
}

PoolResult max_pool2d(const Tensor& x, std::int64_t kernel, std::int64_t stride) {
  require_float4d(x, "input");
  if (kernel < 1 || stride < 1) throw std::invalid_argument("max_pool2d requires kernel >= 1 and stride >= 1");
  const std::int64_t n = x.size(0);
  const std::int64_t c = x.size(1);
  const std::int64_t h = x.size(2);
  const std::int64_t w = x.size(3);
  if (h < kernel || w < kernel) throw std::invalid_argument("max_pool2d window larger than input");
  const std::int64_t oh = (h - kernel) / stride + 1;
  const std::int64_t ow = (w - kernel) / stride + 1;

  const Tensor xc = x.contiguous();
  PoolResult r{Tensor::empty({n, c, oh, ow}), Tensor::empty({n, c, oh, ow}, DType::Int32)};
  const float* px = xc.data<float>();
  float* po = r.out.data<float>();
  std::int32_t* pi = r.indices.data<std::int32_t>();

#pragma omp parallel for schedule(static) if (n * c * h * w >= (1 << 16))
  for (std::int64_t plane = 0; plane < n * c; ++plane) {
    const float* src = px + plane * h * w;
    for (std::int64_t oy = 0; oy < oh; ++oy) {
      for (std::int64_t ox = 0; ox < ow; ++ox) {
        float best = -std::numeric_limits<float>::infinity();
        std::int64_t best_at = (oy * stride) * w + ox * stride;
        for (std::int64_t ky = 0; ky < kernel; ++ky) {
          for (std::int64_t kx = 0; kx < kernel; ++kx) {
            const std::int64_t at = (oy * stride + ky) * w + ox * stride + kx;
            if (src[at] > best) {
              best = src[at];
              best_at = at;
            }
          }
        }
        po[(plane * oh + oy) * ow + ox] = best;
        pi[(plane * oh + oy) * ow + ox] = static_cast<std::int32_t>(best_at);
      }
    }
  }
  return r;
}

Tensor max_pool2d_backward(const Tensor& grad, const Tensor& indices, const Shape& input_shape) {
  const Tensor gc = grad.contiguous();
  const std::int64_t planes = input_shape[0] * input_shape[1];
  const std::int64_t area = input_shape[2] * input_shape[3];
  const std::int64_t out_area = grad.size(2) * grad.size(3);
  Tensor dx = Tensor::zeros(input_shape);
  const float* pg = gc.data<float>();
  const std::int32_t* pi = indices.data<std::int32_t>();
  float* pdx = dx.data<float>();
#pragma omp parallel for schedule(static) if (planes * area >= (1 << 16))
  for (std::int64_t plane = 0; plane < planes; ++plane) {
    for (std::int64_t k = 0; k < out_area; ++k) {
      pdx[plane * area + pi[plane * out_area + k]] += pg[plane * out_area + k];
    }
  }
  return dx;
}

}  // namespace tf::ops
