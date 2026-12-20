#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>

#include "core/arena.hpp"

namespace tf {

class Storage {
 public:
  static std::shared_ptr<Storage> allocate(std::size_t nbytes, Arena& arena = global_arena()) {
    void* data = arena.allocate(nbytes);
    return std::shared_ptr<Storage>(new Storage(data, nbytes, &arena, nullptr));
  }

  // Borrows memory owned elsewhere (e.g. a NumPy buffer). The caller guarantees
  // alignment is sufficient for unaligned SIMD loads only; kernels never assume
  // kAlignment on external storage.
  static std::shared_ptr<Storage> wrap_external(void* data, std::size_t nbytes,
                                                std::function<void()> release) {
    return std::shared_ptr<Storage>(new Storage(data, nbytes, nullptr, std::move(release)));
  }

  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;

  ~Storage() {
    if (arena_ != nullptr) {
      arena_->deallocate(data_, nbytes_);
    } else if (release_) {
      release_();
    }
  }

  [[nodiscard]] void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t nbytes() const noexcept { return nbytes_; }
  [[nodiscard]] bool is_external() const noexcept { return arena_ == nullptr; }

 private:
  Storage(void* data, std::size_t nbytes, Arena* arena, std::function<void()> release)
      : data_(data), nbytes_(nbytes), arena_(arena), release_(std::move(release)) {}

  void* data_;
  std::size_t nbytes_;
  Arena* arena_;
  std::function<void()> release_;
};

}  // namespace tf
