#pragma once

#include <cstdint>
#include <vector>

#include "core/tensor.hpp"

namespace tf::ops {

// Gathers rows along dim 0: out[k] = x[indices[k]]. Works for every dtype.
[[nodiscard]] Tensor index_select(const Tensor& x, const Tensor& indices);

// Adds row k of `rows` [K, D] into out[indices[k]] of a zero [num_rows, D]
// tensor (the adjoint of index_select).
[[nodiscard]] Tensor scatter_add_rows(const Tensor& rows, const Tensor& indices, std::int64_t num_rows);

// [size, size] float tensor holding `masked_value` strictly above the diagonal
// and 0 elsewhere, for additive causal attention masks.
[[nodiscard]] Tensor causal_mask(std::int64_t size, double masked_value);

// Index of the maximum along the last dimension (first on ties) as int32.
[[nodiscard]] Tensor argmax_last(const Tensor& x);

// Number of positions where two int32 tensors of equal shape agree.
[[nodiscard]] std::int64_t count_equal(const Tensor& a, const Tensor& b);

// [n] int32 tensor holding 0..n-1.
[[nodiscard]] Tensor arange(std::int64_t n);

// Concatenates same-dtype tensors along `dim` (all other dims must match).
[[nodiscard]] Tensor cat(const std::vector<Tensor>& tensors, std::int64_t dim);

// For a 1-D int32 `data` and int32 `starts` [B]: out[b, i] = data[starts[b] + offset + i].
[[nodiscard]] Tensor gather_windows(const Tensor& data, const Tensor& starts, std::int64_t length,
                                    std::int64_t offset = 0);

}  // namespace tf::ops
