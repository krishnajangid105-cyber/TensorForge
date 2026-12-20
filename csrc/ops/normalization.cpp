#include "ops/normalization.hpp"

#include <cmath>
#include <stdexcept>

namespace tf::ops {

namespace {
constexpr std::int64_t kParallelElements = 1 << 15;

void check_param(const Tensor& t, std::int64_t d) {
  if (t.dtype() != DType::Float32 || t.ndim() != 1 || t.size(0) != d) {
    throw std::invalid_argument("layer_norm parameters must be float32 tensors of shape [D]");
  }
}
}  // namespace

LayerNormForward layer_norm_forward(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps) {
  if (x.dtype() != DType::Float32 || x.ndim() < 1) throw std::invalid_argument("layer_norm requires float32 input");
  const std::int64_t d = x.size(-1);
  check_param(weight, d);
  check_param(bias, d);
  const Tensor xc = x.contiguous();
  const Tensor wc = weight.contiguous();
  const Tensor bc = bias.contiguous();
  const std::int64_t rows = d == 0 ? 0 : x.numel() / d;

  LayerNormForward r{Tensor::empty(x.shape()), Tensor::empty(x.shape()), Tensor::empty({rows})};
  const float* px = xc.data<float>();
  const float* pw = wc.data<float>();
  const float* pb = bc.data<float>();
  float* po = r.out.data<float>();
  float* ph = r.xhat.data<float>();
  float* pr = r.rstd.data<float>();

#pragma omp parallel for schedule(static) if (rows * d >= kParallelElements)
  for (std::int64_t i = 0; i < rows; ++i) {
    const float* row = px + i * d;
    float mean = 0.0f;
    for (std::int64_t j = 0; j < d; ++j) mean += row[j];
    mean /= static_cast<float>(d);
    float var = 0.0f;
    for (std::int64_t j = 0; j < d; ++j) var += (row[j] - mean) * (row[j] - mean);
    var /= static_cast<float>(d);
    const float rstd = 1.0f / std::sqrt(var + eps);
    pr[i] = rstd;
    for (std::int64_t j = 0; j < d; ++j) {
      const float xh = (row[j] - mean) * rstd;
      ph[i * d + j] = xh;
      po[i * d + j] = xh * pw[j] + pb[j];
    }
  }
  return r;
}

LayerNormGrads layer_norm_backward(const Tensor& grad, const Tensor& xhat, const Tensor& rstd, const Tensor& weight,
                                   bool need_dx, bool need_params) {
  const std::int64_t d = xhat.size(-1);
  const std::int64_t rows = d == 0 ? 0 : xhat.numel() / d;
  const Tensor g = grad.contiguous();
  const Tensor wc = weight.contiguous();
  const float* pg = g.data<float>();
  const float* ph = xhat.data<float>();
  const float* pr = rstd.data<float>();
  const float* pw = wc.data<float>();

  LayerNormGrads out;
  if (need_dx) {
    out.dx = Tensor::empty(xhat.shape());
    float* pdx = out.dx.data<float>();
#pragma omp parallel for schedule(static) if (rows * d >= kParallelElements)
    for (std::int64_t i = 0; i < rows; ++i) {
      float mean_dxhat = 0.0f;
      float mean_dxhat_xhat = 0.0f;
      for (std::int64_t j = 0; j < d; ++j) {
        const float dxhat = pg[i * d + j] * pw[j];
        mean_dxhat += dxhat;
        mean_dxhat_xhat += dxhat * ph[i * d + j];
      }
      mean_dxhat /= static_cast<float>(d);
      mean_dxhat_xhat /= static_cast<float>(d);
      for (std::int64_t j = 0; j < d; ++j) {
        const float dxhat = pg[i * d + j] * pw[j];
        pdx[i * d + j] = pr[i] * (dxhat - mean_dxhat - ph[i * d + j] * mean_dxhat_xhat);
      }
    }
  }
  if (need_params) {
    out.dweight = Tensor::zeros({d});
    out.dbias = Tensor::zeros({d});
    float* pdw = out.dweight.data<float>();
    float* pdb = out.dbias.data<float>();
    for (std::int64_t i = 0; i < rows; ++i) {
      for (std::int64_t j = 0; j < d; ++j) {
        pdw[j] += pg[i * d + j] * ph[i * d + j];
        pdb[j] += pg[i * d + j];
      }
    }
  }
  return out;
}

}  // namespace tf::ops
