#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "core/storage.hpp"

namespace tf {

namespace autograd {
class Node;
}

using Shape = std::vector<std::int64_t>;

enum class DType : std::uint8_t { Float32, Int32, Int8 };

constexpr std::size_t itemsize(DType dtype) noexcept {
  switch (dtype) {
    case DType::Float32:
    case DType::Int32:
      return 4;
    case DType::Int8:
      return 1;
  }
  return 0;
}

constexpr const char* dtype_name(DType dtype) noexcept {
  switch (dtype) {
    case DType::Float32:
      return "float32";
    case DType::Int32:
      return "int32";
    case DType::Int8:
      return "int8";
  }
  return "unknown";
}

template <class T>
constexpr DType dtype_of() {
  if constexpr (std::is_same_v<T, float>) {
    return DType::Float32;
  } else if constexpr (std::is_same_v<T, std::int32_t>) {
    return DType::Int32;
  } else if constexpr (std::is_same_v<T, std::int8_t>) {
    return DType::Int8;
  } else {
    static_assert(!sizeof(T), "unsupported tensor element type");
  }
}

template <class T>
struct TypeTag {
  using type = T;
};

template <class F>
void dispatch_dtype(DType dtype, F&& f) {
  switch (dtype) {
    case DType::Float32:
      f(TypeTag<float>{});
      return;
    case DType::Int32:
      f(TypeTag<std::int32_t>{});
      return;
    case DType::Int8:
      f(TypeTag<std::int8_t>{});
      return;
  }
  throw std::invalid_argument("unknown dtype");
}

std::int64_t numel_of(const Shape& shape);
Shape contiguous_strides(const Shape& shape);
Shape broadcast_shapes(const Shape& a, const Shape& b);

// Handle to a strided view over reference-counted storage. Copying a Tensor
// shares identity (and, from Phase 3 on, autograd state); view-producing
// methods return a new Tensor that aliases the same Storage.
class Tensor {
 public:
  Tensor() = default;

  static Tensor empty(const Shape& shape, DType dtype = DType::Float32,
                      Arena& arena = global_arena());
  static Tensor zeros(const Shape& shape, DType dtype = DType::Float32,
                      Arena& arena = global_arena());
  static Tensor full(const Shape& shape, double value, DType dtype = DType::Float32,
                     Arena& arena = global_arena());
  static Tensor from_storage(std::shared_ptr<Storage> storage, Shape shape, Shape strides,
                             std::int64_t offset, DType dtype);

  [[nodiscard]] bool defined() const noexcept { return impl_ != nullptr; }
  // Stable for the lifetime of the tensor handle; used by the tracer to recognise values.
  [[nodiscard]] const void* id() const noexcept { return impl_.get(); }
  [[nodiscard]] const Shape& shape() const;
  [[nodiscard]] const Shape& strides() const;
  [[nodiscard]] std::int64_t offset() const;
  [[nodiscard]] DType dtype() const;
  [[nodiscard]] std::int64_t ndim() const;
  [[nodiscard]] std::int64_t numel() const;
  [[nodiscard]] std::int64_t size(std::int64_t dim) const;
  [[nodiscard]] bool is_contiguous() const;
  [[nodiscard]] const std::shared_ptr<Storage>& storage() const;
  [[nodiscard]] bool shares_storage_with(const Tensor& other) const;

  [[nodiscard]] bool requires_grad() const;
  void set_requires_grad(bool value);

  // Autograd state. A tensor is a leaf when it has no grad_fn; leaves
  // accumulate into grad(), which is undefined until the first backward pass.
  [[nodiscard]] Tensor grad() const;
  void set_grad(Tensor grad);
  [[nodiscard]] const std::shared_ptr<autograd::Node>& grad_fn() const;
  void set_grad_fn(std::shared_ptr<autograd::Node> fn);
  [[nodiscard]] bool is_leaf() const;
  [[nodiscard]] std::shared_ptr<autograd::Node> grad_accumulator() const;
  void set_grad_accumulator(const std::shared_ptr<autograd::Node>& node) const;
  // Aliases the same storage with no autograd history.
  [[nodiscard]] Tensor detach() const;

  // Address of the first logical element (storage base + offset).
  [[nodiscard]] void* data_ptr() const;

  template <class T>
  [[nodiscard]] T* data() const {
    if (dtype() != dtype_of<T>()) throw std::invalid_argument("tensor dtype does not match requested element type");
    return static_cast<T*>(data_ptr());
  }

  [[nodiscard]] Tensor view(Shape shape) const;
  [[nodiscard]] Tensor reshape(Shape shape) const;
  [[nodiscard]] Tensor transpose(std::int64_t dim0, std::int64_t dim1) const;
  [[nodiscard]] Tensor permute(const std::vector<std::int64_t>& dims) const;
  [[nodiscard]] Tensor slice(std::int64_t dim, std::optional<std::int64_t> start,
                             std::optional<std::int64_t> stop, std::int64_t step = 1) const;
  [[nodiscard]] Tensor select(std::int64_t dim, std::int64_t index) const;
  [[nodiscard]] Tensor unsqueeze(std::int64_t dim) const;
  [[nodiscard]] Tensor squeeze(std::optional<std::int64_t> dim = std::nullopt) const;
  [[nodiscard]] Tensor expand(const Shape& shape) const;
  [[nodiscard]] Tensor contiguous() const;
  [[nodiscard]] Tensor clone() const;

 private:
  struct Impl;
  explicit Tensor(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {}
  [[nodiscard]] Tensor alias(Shape shape, Shape strides, std::int64_t offset) const;

  std::shared_ptr<Impl> impl_;
};

}  // namespace tf
