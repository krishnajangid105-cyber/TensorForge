#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <new>
#include <vector>

namespace tf {

inline constexpr std::size_t kAlignment = 32;

struct ArenaStats {
  std::size_t allocations = 0;
  std::size_t deallocations = 0;
  std::size_t reuse_hits = 0;
  std::size_t heap_allocations = 0;
  std::size_t slab_bytes = 0;
  std::size_t bytes_in_use = 0;
  std::size_t peak_bytes_in_use = 0;
};

// Power-of-two size classes up to kMaxPooled are carved from 4 MiB slabs and
// recycled through per-class free lists; larger requests fall back to the
// aligned heap. Every block is kAlignment-aligned because slabs are aligned and
// all class sizes are multiples of kAlignment.
class Arena {
 public:
  static constexpr std::size_t kMinShift = 6;
  static constexpr std::size_t kMaxShift = 18;
  static constexpr std::size_t kMinBlock = std::size_t{1} << kMinShift;
  static constexpr std::size_t kMaxPooled = std::size_t{1} << kMaxShift;
  static constexpr std::size_t kSlabSize = std::size_t{4} << 20;

  Arena() = default;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  ~Arena() {
    for (void* slab : slabs_) std::free(slab);
  }

  [[nodiscard]] void* allocate(std::size_t nbytes) {
    std::lock_guard lock(mutex_);
    ++stats_.allocations;
    stats_.bytes_in_use += nbytes;
    stats_.peak_bytes_in_use = std::max(stats_.peak_bytes_in_use, stats_.bytes_in_use);
    if (nbytes > kMaxPooled) {
      ++stats_.heap_allocations;
      return heap_alloc(nbytes);
    }
    const std::size_t cls = size_class(nbytes);
    auto& list = free_lists_[cls];
    if (!list.empty()) {
      void* block = list.back();
      list.pop_back();
      ++stats_.reuse_hits;
      return block;
    }
    return carve(kMinBlock << cls);
  }

  void deallocate(void* ptr, std::size_t nbytes) noexcept {
    if (ptr == nullptr) return;
    std::lock_guard lock(mutex_);
    ++stats_.deallocations;
    stats_.bytes_in_use -= nbytes;
    if (nbytes > kMaxPooled) {
      std::free(ptr);
      return;
    }
    free_lists_[size_class(nbytes)].push_back(ptr);
  }

  [[nodiscard]] ArenaStats stats() const {
    std::lock_guard lock(mutex_);
    return stats_;
  }

  void reset_counters() {
    std::lock_guard lock(mutex_);
    stats_.allocations = 0;
    stats_.deallocations = 0;
    stats_.reuse_hits = 0;
    stats_.heap_allocations = 0;
    stats_.peak_bytes_in_use = stats_.bytes_in_use;
  }

 private:
  static constexpr std::size_t kNumClasses = kMaxShift - kMinShift + 1;

  static std::size_t size_class(std::size_t nbytes) noexcept {
    const std::size_t block = std::bit_ceil(std::max(nbytes, kMinBlock));
    return static_cast<std::size_t>(std::countr_zero(block)) - kMinShift;
  }

  static void* heap_alloc(std::size_t nbytes) {
    const std::size_t rounded = (nbytes + kAlignment - 1) & ~(kAlignment - 1);
    void* ptr = std::aligned_alloc(kAlignment, rounded);
    if (ptr == nullptr) throw std::bad_alloc();
    return ptr;
  }

  void* carve(std::size_t block) {
    if (slabs_.empty() || slab_used_ + block > kSlabSize) {
      slabs_.push_back(heap_alloc(kSlabSize));
      slab_used_ = 0;
      stats_.slab_bytes += kSlabSize;
    }
    void* ptr = static_cast<std::byte*>(slabs_.back()) + slab_used_;
    slab_used_ += block;
    return ptr;
  }

  mutable std::mutex mutex_;
  std::array<std::vector<void*>, kNumClasses> free_lists_;
  std::vector<void*> slabs_;
  std::size_t slab_used_ = 0;
  ArenaStats stats_;
};

// Intentionally leaked so Storage objects held by static tensors can release
// their blocks during process teardown.
inline Arena& global_arena() {
  static Arena* arena = new Arena();
  return *arena;
}

}  // namespace tf
