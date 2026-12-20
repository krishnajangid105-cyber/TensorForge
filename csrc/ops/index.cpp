#include "ops/index.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace tf::ops {

namespace {
void require_indices(const Tensor& indices) {
  if (indices.dtype() != DType::Int32 || indices.ndim() != 1) {
    throw std::invalid_argument("indices must be a 1-D int32 tensor");
  }
}
}  // namespace

Tensor index_select(const Tensor& x, const Tensor& indices) {
  require_indices(indices);
  if (x.ndim() < 1) throw std::invalid_argument("index_select requires at least 1-D input");
  const Tensor src = x.contiguous();
  const Tensor idx = indices.contiguous();
  const std::int64_t rows = x.size(0);
  const std::int64_t count = idx.size(0);
  const std::size_t row_bytes =
      rows == 0 ? 0 : static_cast<std::size_t>(x.numel() / rows) * itemsize(x.dtype());

  Shape shape = x.shape();
  shape[0] = count;
  Tensor out = Tensor::empty(shape, x.dtype());
  const auto* in = static_cast<const std::byte*>(src.data_ptr());
  auto* dst = static_cast<std::byte*>(out.data_ptr());
  const std::int32_t* ids = idx.data<std::int32_t>();
  for (std::int64_t k = 0; k < count; ++k) {
    if (ids[k] < 0 || ids[k] >= rows) {
      throw std::out_of_range("index " + std::to_string(ids[k]) + " is out of range for " + std::to_string(rows) +
                              " rows");
    }
    std::memcpy(dst + static_cast<std::size_t>(k) * row_bytes, in + static_cast<std::size_t>(ids[k]) * row_bytes,
                row_bytes);
  }
  return out;
}

Tensor scatter_add_rows(const Tensor& rows, const Tensor& indices, std::int64_t num_rows) {
  require_indices(indices);
  if (rows.ndim() != 2 || rows.dtype() != DType::Float32 || rows.size(0) != indices.size(0)) {
    throw std::invalid_argument("scatter_add_rows expects float32 rows [K, D] matching indices [K]");
  }
  const Tensor src = rows.contiguous();
  const Tensor idx = indices.contiguous();
  const std::int64_t d = rows.size(1);
  Tensor out = Tensor::zeros({num_rows, d});
  const float* in = src.data<float>();
  float* dst = out.data<float>();
  const std::int32_t* ids = idx.data<std::int32_t>();
  for (std::int64_t k = 0; k < idx.size(0); ++k) {
    if (ids[k] < 0 || ids[k] >= num_rows) throw std::out_of_range("scatter index out of range");
    float* row = dst + static_cast<std::int64_t>(ids[k]) * d;
    const float* g = in + k * d;
    for (std::int64_t j = 0; j < d; ++j) row[j] += g[j];
  }
  return out;
}

Tensor causal_mask(std::int64_t size, double masked_value) {
  Tensor out = Tensor::zeros({size, size});
  float* p = out.data<float>();
  for (std::int64_t i = 0; i < size; ++i) {
    for (std::int64_t j = i + 1; j < size; ++j) p[i * size + j] = static_cast<float>(masked_value);
  }
  return out;
}

Tensor argmax_last(const Tensor& x) {
  if (x.dtype() != DType::Float32 || x.ndim() < 1 || x.size(-1) == 0) {
    throw std::invalid_argument("argmax_last requires a non-empty float32 tensor");
  }
  const Tensor xc = x.contiguous();
  const std::int64_t d = x.size(-1);
  const std::int64_t rows = x.numel() / d;
  Shape shape(x.shape().begin(), x.shape().end() - 1);
  Tensor out = Tensor::empty(shape, DType::Int32);
  const float* in = xc.data<float>();
  std::int32_t* dst = out.data<std::int32_t>();
  for (std::int64_t i = 0; i < rows; ++i) {
    std::int64_t best = 0;
    for (std::int64_t j = 1; j < d; ++j) {
      if (in[i * d + j] > in[i * d + best]) best = j;
    }
    dst[i] = static_cast<std::int32_t>(best);
  }
  return out;
}

std::int64_t count_equal(const Tensor& a, const Tensor& b) {
  if (a.dtype() != DType::Int32 || b.dtype() != DType::Int32 || a.shape() != b.shape()) {
    throw std::invalid_argument("count_equal requires int32 tensors of equal shape");
  }
  const Tensor ac = a.contiguous();
  const Tensor bc = b.contiguous();
  std::int64_t count = 0;
  for (std::int64_t i = 0; i < a.numel(); ++i) count += ac.data<std::int32_t>()[i] == bc.data<std::int32_t>()[i];
  return count;
}

Tensor arange(std::int64_t n) {
  if (n < 0) throw std::invalid_argument("arange requires n >= 0");
  Tensor out = Tensor::empty({n}, DType::Int32);
  for (std::int64_t i = 0; i < n; ++i) out.data<std::int32_t>()[i] = static_cast<std::int32_t>(i);
  return out;
}

Tensor cat(const std::vector<Tensor>& tensors, std::int64_t dim) {
  if (tensors.empty()) throw std::invalid_argument("cat requires at least one tensor");
  const Tensor& first = tensors[0];
  const std::int64_t nd = first.ndim();
  if (dim < -nd || dim >= nd) throw std::out_of_range("cat dimension out of range");
  if (dim < 0) dim += nd;
  Shape shape = first.shape();
  shape[static_cast<std::size_t>(dim)] = 0;
  for (const Tensor& t : tensors) {
    if (t.dtype() != first.dtype() || t.ndim() != nd) throw std::invalid_argument("cat requires matching dtype and rank");
    for (std::int64_t d = 0; d < nd; ++d) {
      if (d != dim && t.size(d) != first.size(d)) throw std::invalid_argument("cat requires matching non-concatenated dims");
    }
    shape[static_cast<std::size_t>(dim)] += t.size(dim);
  }
  std::int64_t outer = 1;
  std::int64_t inner = 1;
  for (std::int64_t d = 0; d < dim; ++d) outer *= first.size(d);
  for (std::int64_t d = dim + 1; d < nd; ++d) inner *= first.size(d);
  const std::size_t isz = itemsize(first.dtype());

  Tensor out = Tensor::empty(shape, first.dtype());
  auto* dst = static_cast<std::byte*>(out.data_ptr());
  const std::size_t out_row = static_cast<std::size_t>(shape[static_cast<std::size_t>(dim)] * inner) * isz;
  std::size_t column = 0;
  for (const Tensor& t : tensors) {
    const Tensor src = t.contiguous();
    const std::size_t chunk = static_cast<std::size_t>(t.size(dim) * inner) * isz;
    for (std::int64_t o = 0; o < outer; ++o) {
      std::memcpy(dst + static_cast<std::size_t>(o) * out_row + column,
                  static_cast<const std::byte*>(src.data_ptr()) + static_cast<std::size_t>(o) * chunk, chunk);
    }
    column += chunk;
  }
  return out;
}

Tensor gather_windows(const Tensor& data, const Tensor& starts, std::int64_t length, std::int64_t offset) {
  require_indices(starts);
  if (data.dtype() != DType::Int32 || data.ndim() != 1) throw std::invalid_argument("data must be a 1-D int32 tensor");
  if (length < 0) throw std::invalid_argument("window length must be non-negative");
  const Tensor src = data.contiguous();
  const Tensor idx = starts.contiguous();
  const std::int64_t count = idx.size(0);
  Tensor out = Tensor::empty({count, length}, DType::Int32);
  for (std::int64_t b = 0; b < count; ++b) {
    const std::int64_t begin = static_cast<std::int64_t>(idx.data<std::int32_t>()[b]) + offset;
    if (begin < 0 || begin + length > data.size(0)) throw std::out_of_range("window extends past the end of the data");
    std::memcpy(out.data<std::int32_t>() + b * length, src.data<std::int32_t>() + begin,
                static_cast<std::size_t>(length) * sizeof(std::int32_t));
  }
  return out;
}

}  // namespace tf::ops
