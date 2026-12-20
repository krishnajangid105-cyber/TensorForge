#pragma once

#include <cstdint>

#include "core/tensor.hpp"

namespace tf {

// Process-global xoshiro256** generator; not thread-safe.
void manual_seed(std::uint64_t seed);

[[nodiscard]] Tensor rand(const Shape& shape);
[[nodiscard]] Tensor randn(const Shape& shape);
// Uniform int32 values in [low, high).
[[nodiscard]] Tensor randint(std::int32_t low, std::int32_t high, const Shape& shape);
[[nodiscard]] Tensor randperm(std::int64_t n);

// Draws one category per row of a non-negative float [rows, V] tensor with
// probabilities proportional to the entries; returns int32 [rows].
[[nodiscard]] Tensor multinomial(const Tensor& weights);

}  // namespace tf
