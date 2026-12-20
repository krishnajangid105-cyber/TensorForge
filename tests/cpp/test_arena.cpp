#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

#include "core/arena.hpp"
#include "core/storage.hpp"

using tf::Arena;

TEST(Arena, AllocationsAreAligned) {
  Arena arena;
  for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{31}, std::size_t{64}, std::size_t{100},
                        std::size_t{4096}, std::size_t{300000}, std::size_t{5} << 20}) {
    void* p = arena.allocate(n);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(p) % tf::kAlignment, 0u) << "size " << n;
    arena.deallocate(p, n);
  }
}

TEST(Arena, FreedBlockIsReusedWithinSizeClass) {
  Arena arena;
  void* a = arena.allocate(1000);
  arena.deallocate(a, 1000);
  void* b = arena.allocate(900);
  EXPECT_EQ(a, b);
  EXPECT_EQ(arena.stats().reuse_hits, 1u);
  arena.deallocate(b, 900);
}

TEST(Arena, DifferentClassesDoNotShareBlocks) {
  Arena arena;
  void* a = arena.allocate(100);
  arena.deallocate(a, 100);
  void* b = arena.allocate(5000);
  EXPECT_NE(a, b);
  EXPECT_EQ(arena.stats().reuse_hits, 0u);
  arena.deallocate(b, 5000);
}

TEST(Arena, LiveBlocksNeverOverlap) {
  Arena arena;
  std::vector<std::pair<unsigned char*, std::size_t>> blocks;
  std::set<void*> seen;
  for (std::size_t i = 0; i < 2000; ++i) {
    const std::size_t n = 1 + (i * 37) % 9000;
    auto* p = static_cast<unsigned char*>(arena.allocate(n));
    ASSERT_TRUE(seen.insert(p).second);
    std::memset(p, static_cast<int>(i & 0xFF), n);
    blocks.emplace_back(p, n);
  }
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    for (std::size_t j = 0; j < blocks[i].second; ++j) {
      ASSERT_EQ(blocks[i].first[j], static_cast<unsigned char>(i & 0xFF));
    }
  }
  for (auto& [p, n] : blocks) arena.deallocate(p, n);
  EXPECT_EQ(arena.stats().bytes_in_use, 0u);
}

TEST(Arena, SlabsGrowOnDemand) {
  Arena arena;
  std::vector<void*> blocks;
  for (int i = 0; i < 40; ++i) blocks.push_back(arena.allocate(Arena::kMaxPooled));
  EXPECT_EQ(arena.stats().slab_bytes, 3 * Arena::kSlabSize);
  EXPECT_EQ(arena.stats().heap_allocations, 0u);
  for (void* p : blocks) arena.deallocate(p, Arena::kMaxPooled);
}

TEST(Arena, LargeRequestsFallBackToAlignedHeap) {
  Arena arena;
  const std::size_t n = Arena::kMaxPooled + 1;
  void* p = arena.allocate(n);
  EXPECT_EQ(arena.stats().heap_allocations, 1u);
  EXPECT_EQ(arena.stats().slab_bytes, 0u);
  arena.deallocate(p, n);
  EXPECT_EQ(arena.stats().bytes_in_use, 0u);
}

TEST(Arena, StatsTrackPeakAndReset) {
  Arena arena;
  void* a = arena.allocate(1000);
  void* b = arena.allocate(2000);
  arena.deallocate(a, 1000);
  EXPECT_EQ(arena.stats().peak_bytes_in_use, 3000u);
  EXPECT_EQ(arena.stats().bytes_in_use, 2000u);
  arena.reset_counters();
  EXPECT_EQ(arena.stats().allocations, 0u);
  EXPECT_EQ(arena.stats().peak_bytes_in_use, 2000u);
  arena.deallocate(b, 2000);
}

TEST(Storage, ReturnsBlockToArenaOnDestruction) {
  Arena arena;
  void* first;
  {
    auto s = tf::Storage::allocate(256, arena);
    first = s->data();
    EXPECT_FALSE(s->is_external());
  }
  EXPECT_EQ(arena.stats().bytes_in_use, 0u);
  auto again = tf::Storage::allocate(256, arena);
  EXPECT_EQ(again->data(), first);
}

TEST(Storage, ExternalReleaseRunsOnceWhenLastOwnerDrops) {
  int releases = 0;
  alignas(32) float buffer[8] = {};
  auto s = tf::Storage::wrap_external(buffer, sizeof(buffer), [&] { ++releases; });
  auto copy = s;
  EXPECT_TRUE(s->is_external());
  s.reset();
  EXPECT_EQ(releases, 0);
  copy.reset();
  EXPECT_EQ(releases, 1);
}
