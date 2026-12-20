#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "core/tensor.hpp"

namespace tf::ops::detail {

inline constexpr std::int64_t kParallelThreshold = 1 << 15;
inline constexpr std::int64_t kChunk = 1 << 13;


// Iteration space shared by N operands after dropping unit dims and merging
// dims that are jointly contiguous for every operand.
template <std::size_t N>
struct Plan {
  Shape shape;
  std::array<Shape, N> strides;
};

template <std::size_t N>
Plan<N> make_plan(const Shape& shape, const std::array<Shape, N>& strides) {
  Plan<N> plan;
  for (std::size_t d = 0; d < shape.size(); ++d) {
    if (shape[d] == 0) {
      Plan<N> empty;
      empty.shape = {0};
      for (auto& s : empty.strides) s = {1};
      return empty;
    }
    if (shape[d] == 1) continue;
    bool merge = !plan.shape.empty();
    for (std::size_t n = 0; merge && n < N; ++n) {
      merge = plan.strides[n].back() == strides[n][d] * shape[d];
    }
    if (merge) {
      plan.shape.back() *= shape[d];
      for (std::size_t n = 0; n < N; ++n) plan.strides[n].back() = strides[n][d];
    } else {
      plan.shape.push_back(shape[d]);
      for (std::size_t n = 0; n < N; ++n) plan.strides[n].push_back(strides[n][d]);
    }
  }
  if (plan.shape.empty()) {
    plan.shape = {1};
    for (auto& s : plan.strides) s = {0};
  }
  return plan;
}

// Calls row(offsets, length, inner_strides) once per innermost row. Safe to
// parallelize only when distinct rows write disjoint outputs.
template <std::size_t N, class Row>
void for_each_row(const Plan<N>& plan, bool allow_parallel, Row&& row) {
  const auto nd = static_cast<std::int64_t>(plan.shape.size());
  const std::int64_t inner = plan.shape.back();
  if (inner == 0) return;
  std::int64_t total = 1;
  for (std::int64_t s : plan.shape) total *= s;
  const std::int64_t outer = total / inner;
  std::array<std::int64_t, N> inner_strides{};
  for (std::size_t n = 0; n < N; ++n) inner_strides[n] = plan.strides[n].back();

  const bool parallel = allow_parallel && total >= kParallelThreshold && omp_get_max_threads() > 1;

  if (nd == 1) {
    if (!parallel) {
      row(std::array<std::int64_t, N>{}, inner, inner_strides);
      return;
    }
    const std::int64_t chunks = (inner + kChunk - 1) / kChunk;
#pragma omp parallel for schedule(static)
    for (std::int64_t c = 0; c < chunks; ++c) {
      const std::int64_t begin = c * kChunk;
      std::array<std::int64_t, N> off{};
      for (std::size_t n = 0; n < N; ++n) off[n] = begin * inner_strides[n];
      row(off, std::min(kChunk, inner - begin), inner_strides);
    }
    return;
  }

  const auto run = [&](std::int64_t begin, std::int64_t end) {
    std::array<std::int64_t, N> off{};
    std::vector<std::int64_t> index(static_cast<std::size_t>(nd - 1), 0);
    std::int64_t rem = begin;
    for (std::int64_t d = nd - 2; d >= 0; --d) {
      const auto ud = static_cast<std::size_t>(d);
      index[ud] = rem % plan.shape[ud];
      rem /= plan.shape[ud];
      for (std::size_t n = 0; n < N; ++n) off[n] += index[ud] * plan.strides[n][ud];
    }
    for (std::int64_t o = begin; o < end; ++o) {
      row(off, inner, inner_strides);
      for (std::int64_t d = nd - 2; d >= 0; --d) {
        const auto ud = static_cast<std::size_t>(d);
        ++index[ud];
        for (std::size_t n = 0; n < N; ++n) off[n] += plan.strides[n][ud];
        if (index[ud] < plan.shape[ud]) break;
        for (std::size_t n = 0; n < N; ++n) off[n] -= plan.strides[n][ud] * plan.shape[ud];
        index[ud] = 0;
      }
    }
  };

  if (!parallel || outer < 2) {
    run(0, outer);
    return;
  }
#pragma omp parallel
  {
    const std::int64_t t = omp_get_thread_num();
    const std::int64_t nt = omp_get_num_threads();
    const std::int64_t begin = outer * t / nt;
    const std::int64_t end = outer * (t + 1) / nt;
    if (begin < end) run(begin, end);
  }
}

}  // namespace tf::ops::detail
