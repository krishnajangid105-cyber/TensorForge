#include "core/tensor.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <string>

namespace tf {

namespace {

std::int64_t normalize_dim(std::int64_t dim, std::int64_t ndim) {
  if (dim < -ndim || dim >= ndim) {
    throw std::out_of_range("dimension " + std::to_string(dim) + " out of range for tensor with " +
                            std::to_string(ndim) + " dimensions");
  }
  return dim < 0 ? dim + ndim : dim;
}

Shape infer_shape(Shape requested, std::int64_t numel) {
  std::int64_t known = 1;
  std::int64_t infer_at = -1;
  for (std::size_t i = 0; i < requested.size(); ++i) {
    if (requested[i] == -1) {
      if (infer_at >= 0) throw std::invalid_argument("only one dimension can be inferred");
      infer_at = static_cast<std::int64_t>(i);
    } else if (requested[i] < 0) {
      throw std::invalid_argument("negative dimension in shape");
    } else {
      known *= requested[i];
    }
  }
  if (infer_at >= 0) {
    if (known == 0 || numel % known != 0) {
      throw std::invalid_argument("shape is invalid for input of size " + std::to_string(numel));
    }
    requested[static_cast<std::size_t>(infer_at)] = numel / known;
  } else if (known != numel) {
    throw std::invalid_argument("shape is invalid for input of size " + std::to_string(numel));
  }
  return requested;
}

// Returns strides that let `new_shape` alias the same elements as a tensor with
// (shape, strides) without copying, or nullopt when the layout forbids it.
std::optional<Shape> view_strides(const Shape& shape, const Shape& strides,
                                  const Shape& new_shape) {
  if (numel_of(shape) == 0 || shape.empty()) return contiguous_strides(new_shape);

  Shape out(new_shape.size());
  std::int64_t view_d = static_cast<std::int64_t>(new_shape.size()) - 1;
  std::int64_t chunk_base_stride = strides.back();
  std::int64_t tensor_numel = 1;
  std::int64_t view_numel = 1;
  for (std::int64_t d = static_cast<std::int64_t>(shape.size()) - 1; d >= 0; --d) {
    tensor_numel *= shape[static_cast<std::size_t>(d)];
    const bool chunk_end =
        d == 0 || (shape[static_cast<std::size_t>(d - 1)] != 1 &&
                   strides[static_cast<std::size_t>(d - 1)] != tensor_numel * chunk_base_stride);
    if (!chunk_end) continue;
    while (view_d >= 0 && (view_numel < tensor_numel || new_shape[static_cast<std::size_t>(view_d)] == 1)) {
      out[static_cast<std::size_t>(view_d)] = view_numel * chunk_base_stride;
      view_numel *= new_shape[static_cast<std::size_t>(view_d)];
      --view_d;
    }
    if (view_numel != tensor_numel) return std::nullopt;
    if (d > 0) {
      chunk_base_stride = strides[static_cast<std::size_t>(d - 1)];
      tensor_numel = 1;
      view_numel = 1;
    }
  }
  if (view_d != -1) return std::nullopt;
  return out;
}

template <class T>
void strided_copy(const T* src, T* dst, const Shape& shape, const Shape& strides) {
  const auto nd = static_cast<std::int64_t>(shape.size());
  if (nd == 0) {
    dst[0] = src[0];
    return;
  }
  const std::int64_t total = numel_of(shape);
  if (total == 0) return;
  const std::int64_t inner = shape[static_cast<std::size_t>(nd - 1)];
  const std::int64_t inner_stride = strides[static_cast<std::size_t>(nd - 1)];
  const std::int64_t outer = total / inner;
  std::vector<std::int64_t> index(static_cast<std::size_t>(nd - 1), 0);
  std::int64_t src_off = 0;
  for (std::int64_t o = 0; o < outer; ++o) {
    const T* row = src + src_off;
    if (inner_stride == 1) {
      std::copy_n(row, inner, dst);
    } else {
      for (std::int64_t j = 0; j < inner; ++j) dst[j] = row[j * inner_stride];
    }
    dst += inner;
    for (std::int64_t d = nd - 2; d >= 0; --d) {
      const auto ud = static_cast<std::size_t>(d);
      ++index[ud];
      src_off += strides[ud];
      if (index[ud] < shape[ud]) break;
      src_off -= strides[ud] * shape[ud];
      index[ud] = 0;
    }
  }
}

}  // namespace

std::int64_t numel_of(const Shape& shape) {
  std::int64_t n = 1;
  for (std::int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("negative dimension in shape");
    n *= d;
  }
  return n;
}

Shape contiguous_strides(const Shape& shape) {
  Shape strides(shape.size());
  std::int64_t acc = 1;
  for (std::size_t i = shape.size(); i-- > 0;) {
    strides[i] = acc;
    acc *= std::max<std::int64_t>(shape[i], 1);
  }
  return strides;
}

Shape broadcast_shapes(const Shape& a, const Shape& b) {
  const std::size_t nd = std::max(a.size(), b.size());
  Shape out(nd);
  for (std::size_t i = 0; i < nd; ++i) {
    const std::int64_t da = i < nd - a.size() ? 1 : a[i - (nd - a.size())];
    const std::int64_t db = i < nd - b.size() ? 1 : b[i - (nd - b.size())];
    if (da != db && da != 1 && db != 1) {
      throw std::invalid_argument("shapes are not broadcastable");
    }
    out[i] = da == 1 ? db : da;
  }
  return out;
}

struct Tensor::Impl {
  std::shared_ptr<Storage> storage;
  Shape shape;
  Shape strides;
  std::int64_t offset = 0;
  DType dtype = DType::Float32;
  bool requires_grad = false;
  Tensor grad;
  std::shared_ptr<autograd::Node> grad_fn;
  std::weak_ptr<autograd::Node> grad_accumulator;
};

Tensor Tensor::from_storage(std::shared_ptr<Storage> storage, Shape shape, Shape strides,
                            std::int64_t offset, DType dtype) {
  if (shape.size() != strides.size()) throw std::invalid_argument("shape and strides rank differ");
  auto impl = std::make_shared<Impl>();
  impl->storage = std::move(storage);
  impl->shape = std::move(shape);
  impl->strides = std::move(strides);
  impl->offset = offset;
  impl->dtype = dtype;
  return Tensor(std::move(impl));
}

Tensor Tensor::empty(const Shape& shape, DType dtype, Arena& arena) {
  const auto nbytes = static_cast<std::size_t>(numel_of(shape)) * itemsize(dtype);
  return from_storage(Storage::allocate(nbytes, arena), shape, contiguous_strides(shape), 0, dtype);
}

Tensor Tensor::zeros(const Shape& shape, DType dtype, Arena& arena) {
  Tensor t = empty(shape, dtype, arena);
  std::memset(t.storage()->data(), 0, t.storage()->nbytes());
  return t;
}

Tensor Tensor::full(const Shape& shape, double value, DType dtype, Arena& arena) {
  Tensor t = empty(shape, dtype, arena);
  dispatch_dtype(dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    std::fill_n(t.data<T>(), t.numel(), static_cast<T>(value));
  });
  return t;
}

const Shape& Tensor::shape() const { return impl_->shape; }
const Shape& Tensor::strides() const { return impl_->strides; }
std::int64_t Tensor::offset() const { return impl_->offset; }
DType Tensor::dtype() const { return impl_->dtype; }
std::int64_t Tensor::ndim() const { return static_cast<std::int64_t>(impl_->shape.size()); }
std::int64_t Tensor::numel() const { return numel_of(impl_->shape); }
const std::shared_ptr<Storage>& Tensor::storage() const { return impl_->storage; }
bool Tensor::requires_grad() const { return impl_->requires_grad; }
void Tensor::set_requires_grad(bool value) {
  if (!value && impl_->grad_fn) throw std::invalid_argument("cannot disable requires_grad on a non-leaf tensor");
  impl_->requires_grad = value;
}

Tensor Tensor::grad() const { return impl_->grad; }
void Tensor::set_grad(Tensor grad) { impl_->grad = std::move(grad); }
const std::shared_ptr<autograd::Node>& Tensor::grad_fn() const { return impl_->grad_fn; }
bool Tensor::is_leaf() const { return impl_->grad_fn == nullptr; }

void Tensor::set_grad_fn(std::shared_ptr<autograd::Node> fn) {
  impl_->grad_fn = std::move(fn);
  impl_->requires_grad = impl_->grad_fn != nullptr;
}

std::shared_ptr<autograd::Node> Tensor::grad_accumulator() const { return impl_->grad_accumulator.lock(); }

void Tensor::set_grad_accumulator(const std::shared_ptr<autograd::Node>& node) const {
  impl_->grad_accumulator = node;
}

Tensor Tensor::detach() const {
  return from_storage(impl_->storage, impl_->shape, impl_->strides, impl_->offset, impl_->dtype);
}

std::int64_t Tensor::size(std::int64_t dim) const {
  return impl_->shape[static_cast<std::size_t>(normalize_dim(dim, ndim()))];
}

bool Tensor::shares_storage_with(const Tensor& other) const {
  return impl_->storage == other.impl_->storage;
}

bool Tensor::is_contiguous() const {
  if (numel() == 0) return true;
  std::int64_t expected = 1;
  for (std::size_t i = impl_->shape.size(); i-- > 0;) {
    if (impl_->shape[i] == 1) continue;
    if (impl_->strides[i] != expected) return false;
    expected *= impl_->shape[i];
  }
  return true;
}

void* Tensor::data_ptr() const {
  return static_cast<std::byte*>(impl_->storage->data()) +
         impl_->offset * static_cast<std::int64_t>(itemsize(impl_->dtype));
}

Tensor Tensor::alias(Shape shape, Shape strides, std::int64_t offset) const {
  return from_storage(impl_->storage, std::move(shape), std::move(strides), offset, impl_->dtype);
}

Tensor Tensor::view(Shape new_shape) const {
  new_shape = infer_shape(std::move(new_shape), numel());
  auto strides = view_strides(impl_->shape, impl_->strides, new_shape);
  if (!strides) {
    throw std::invalid_argument(
        "view is not compatible with the tensor's strides; use reshape() or contiguous()");
  }
  return alias(std::move(new_shape), std::move(*strides), impl_->offset);
}

Tensor Tensor::reshape(Shape new_shape) const {
  new_shape = infer_shape(std::move(new_shape), numel());
  if (auto strides = view_strides(impl_->shape, impl_->strides, new_shape)) {
    return alias(std::move(new_shape), std::move(*strides), impl_->offset);
  }
  return clone().view(std::move(new_shape));
}

Tensor Tensor::transpose(std::int64_t dim0, std::int64_t dim1) const {
  const auto a = static_cast<std::size_t>(normalize_dim(dim0, ndim()));
  const auto b = static_cast<std::size_t>(normalize_dim(dim1, ndim()));
  Shape shape = impl_->shape;
  Shape strides = impl_->strides;
  std::swap(shape[a], shape[b]);
  std::swap(strides[a], strides[b]);
  return alias(std::move(shape), std::move(strides), impl_->offset);
}

Tensor Tensor::permute(const std::vector<std::int64_t>& dims) const {
  if (static_cast<std::int64_t>(dims.size()) != ndim()) {
    throw std::invalid_argument("permute requires one entry per dimension");
  }
  std::vector<bool> seen(dims.size(), false);
  Shape shape(dims.size());
  Shape strides(dims.size());
  for (std::size_t i = 0; i < dims.size(); ++i) {
    const auto d = static_cast<std::size_t>(normalize_dim(dims[i], ndim()));
    if (seen[d]) throw std::invalid_argument("permute contains a repeated dimension");
    seen[d] = true;
    shape[i] = impl_->shape[d];
    strides[i] = impl_->strides[d];
  }
  return alias(std::move(shape), std::move(strides), impl_->offset);
}

Tensor Tensor::slice(std::int64_t dim, std::optional<std::int64_t> start,
                     std::optional<std::int64_t> stop, std::int64_t step) const {
  if (step == 0) throw std::invalid_argument("slice step cannot be zero");
  const auto d = static_cast<std::size_t>(normalize_dim(dim, ndim()));
  const std::int64_t len = impl_->shape[d];

  // Mirrors Python's slice.indices() clamping so results match NumPy exactly.
  const auto clamp = [&](std::int64_t v) {
    if (v < 0) {
      v += len;
      if (v < 0) v = step < 0 ? -1 : 0;
    } else if (v >= len) {
      v = step < 0 ? len - 1 : len;
    }
    return v;
  };
  const std::int64_t lo = start ? clamp(*start) : (step < 0 ? len - 1 : 0);
  const std::int64_t hi = stop ? clamp(*stop) : (step < 0 ? -1 : len);

  std::int64_t count = 0;
  if (step > 0 && lo < hi) count = (hi - lo - 1) / step + 1;
  if (step < 0 && hi < lo) count = (lo - hi - 1) / (-step) + 1;

  Shape shape = impl_->shape;
  Shape strides = impl_->strides;
  shape[d] = count;
  strides[d] *= step;
  const std::int64_t offset = impl_->offset + (count > 0 ? lo * impl_->strides[d] : 0);
  return alias(std::move(shape), std::move(strides), offset);
}

Tensor Tensor::select(std::int64_t dim, std::int64_t index) const {
  const auto d = static_cast<std::size_t>(normalize_dim(dim, ndim()));
  const std::int64_t len = impl_->shape[d];
  if (index < -len || index >= len) {
    throw std::out_of_range("index " + std::to_string(index) + " is out of bounds for dimension of size " +
                            std::to_string(len));
  }
  if (index < 0) index += len;
  Shape shape = impl_->shape;
  Shape strides = impl_->strides;
  const std::int64_t offset = impl_->offset + index * strides[d];
  shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(d));
  strides.erase(strides.begin() + static_cast<std::ptrdiff_t>(d));
  return alias(std::move(shape), std::move(strides), offset);
}

Tensor Tensor::unsqueeze(std::int64_t dim) const {
  const auto d = static_cast<std::size_t>(normalize_dim(dim, ndim() + 1));
  Shape shape = impl_->shape;
  Shape strides = impl_->strides;
  const std::int64_t stride = d < shape.size() ? strides[d] * shape[d] : 1;
  shape.insert(shape.begin() + static_cast<std::ptrdiff_t>(d), 1);
  strides.insert(strides.begin() + static_cast<std::ptrdiff_t>(d), stride);
  return alias(std::move(shape), std::move(strides), impl_->offset);
}

Tensor Tensor::squeeze(std::optional<std::int64_t> dim) const {
  Shape shape;
  Shape strides;
  const std::int64_t only = dim ? normalize_dim(*dim, ndim()) : -1;
  for (std::size_t i = 0; i < impl_->shape.size(); ++i) {
    const bool drop = impl_->shape[i] == 1 && (!dim || static_cast<std::int64_t>(i) == only);
    if (drop) continue;
    shape.push_back(impl_->shape[i]);
    strides.push_back(impl_->strides[i]);
  }
  return alias(std::move(shape), std::move(strides), impl_->offset);
}

Tensor Tensor::expand(const Shape& target) const {
  const std::size_t nd = target.size();
  if (nd < impl_->shape.size()) throw std::invalid_argument("cannot broadcast to fewer dimensions");
  const std::size_t lead = nd - impl_->shape.size();
  Shape strides(nd, 0);
  for (std::size_t i = 0; i < nd; ++i) {
    if (i < lead) continue;
    const std::int64_t have = impl_->shape[i - lead];
    if (have == target[i]) {
      strides[i] = impl_->strides[i - lead];
    } else if (have != 1) {
      throw std::invalid_argument("shape is not broadcastable to the requested shape");
    }
  }
  return alias(target, std::move(strides), impl_->offset);
}

Tensor Tensor::contiguous() const { return is_contiguous() ? *this : clone(); }

Tensor Tensor::clone() const {
  Tensor out = empty(impl_->shape, impl_->dtype);
  dispatch_dtype(impl_->dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    strided_copy(data<T>(), out.data<T>(), impl_->shape, impl_->strides);
  });
  return out;
}

}  // namespace tf
