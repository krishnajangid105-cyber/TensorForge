#include <gtest/gtest.h>

#include <numeric>

#include "core/tensor.hpp"

using tf::DType;
using tf::Shape;
using tf::Tensor;

namespace {

Tensor iota(const Shape& shape) {
  Tensor t = Tensor::empty(shape);
  std::iota(t.data<float>(), t.data<float>() + t.numel(), 0.0f);
  return t;
}

std::vector<float> flatten(const Tensor& t) {
  const Tensor c = t.clone();
  return {c.data<float>(), c.data<float>() + c.numel()};
}

}  // namespace

TEST(TensorCore, ContiguousStrides) {
  EXPECT_EQ(tf::contiguous_strides({2, 3, 4}), (Shape{12, 4, 1}));
  EXPECT_EQ(tf::contiguous_strides({}), Shape{});
  EXPECT_EQ(tf::contiguous_strides({3, 0, 2}), (Shape{2, 2, 1}));
}

TEST(TensorCore, FactoriesAndAlignment) {
  Tensor z = Tensor::zeros({3, 5});
  EXPECT_EQ(reinterpret_cast<std::uintptr_t>(z.data_ptr()) % tf::kAlignment, 0u);
  for (float v : flatten(z)) EXPECT_EQ(v, 0.0f);
  for (float v : flatten(Tensor::full({4}, 2.5))) EXPECT_EQ(v, 2.5f);
  Tensor i8 = Tensor::full({3}, 7, DType::Int8);
  EXPECT_EQ(i8.data<std::int8_t>()[2], 7);
  EXPECT_THROW(static_cast<void>(i8.data<float>()), std::invalid_argument);
}

TEST(TensorCore, TransposeIsZeroCopy) {
  Tensor t = iota({2, 3});
  Tensor tr = t.transpose(0, 1);
  EXPECT_TRUE(tr.shares_storage_with(t));
  EXPECT_EQ(tr.shape(), (Shape{3, 2}));
  EXPECT_EQ(tr.strides(), (Shape{1, 3}));
  EXPECT_FALSE(tr.is_contiguous());
  EXPECT_EQ(flatten(tr), (std::vector<float>{0, 3, 1, 4, 2, 5}));
}

TEST(TensorCore, ContiguousCopiesOnlyWhenNeeded) {
  Tensor t = iota({3, 4});
  EXPECT_TRUE(t.contiguous().shares_storage_with(t));
  Tensor tr = t.transpose(0, 1);
  Tensor c = tr.contiguous();
  EXPECT_FALSE(c.shares_storage_with(t));
  EXPECT_TRUE(c.is_contiguous());
  EXPECT_EQ(flatten(c), flatten(tr));
}

TEST(TensorCore, SliceWithStepsAndNegativeSteps) {
  Tensor t = iota({10});
  EXPECT_EQ(flatten(t.slice(0, 2, 8, 2)), (std::vector<float>{2, 4, 6}));
  EXPECT_EQ(flatten(t.slice(0, std::nullopt, std::nullopt, -3)), (std::vector<float>{9, 6, 3, 0}));
  EXPECT_EQ(flatten(t.slice(0, -3, std::nullopt)), (std::vector<float>{7, 8, 9}));
  EXPECT_EQ(flatten(t.slice(0, 5, 2)).size(), 0u);
  EXPECT_EQ(flatten(t.slice(0, 100, 200)).size(), 0u);
  EXPECT_EQ(flatten(t.slice(0, 7, 2, -2)), (std::vector<float>{7, 5, 3}));
  EXPECT_THROW(t.slice(0, 0, 1, 0), std::invalid_argument);
}

TEST(TensorCore, SelectDropsDimension) {
  Tensor t = iota({3, 4});
  Tensor row = t.select(0, -1);
  EXPECT_EQ(row.shape(), (Shape{4}));
  EXPECT_EQ(flatten(row), (std::vector<float>{8, 9, 10, 11}));
  EXPECT_EQ(flatten(t.select(1, 2)), (std::vector<float>{2, 6, 10}));
  EXPECT_THROW(t.select(0, 3), std::out_of_range);
  EXPECT_THROW(t.select(2, 0), std::out_of_range);
}

TEST(TensorCore, ViewRequiresCompatibleStrides) {
  Tensor t = iota({2, 3, 4});
  EXPECT_EQ(t.view({6, 4}).strides(), (Shape{4, 1}));
  EXPECT_EQ(t.view({-1}).shape(), (Shape{24}));
  EXPECT_THROW(t.view({5, -1}), std::invalid_argument);
  EXPECT_THROW(t.view({2, 3}), std::invalid_argument);

  Tensor tr = t.transpose(0, 2);
  EXPECT_THROW(tr.view({24}), std::invalid_argument);
  Tensor r = tr.reshape({24});
  EXPECT_FALSE(r.shares_storage_with(t));
  EXPECT_EQ(flatten(r), flatten(tr));
}

TEST(TensorCore, ViewSplitsAndMergesAcrossSlicedLayouts) {
  Tensor t = iota({4, 6});
  Tensor cols = t.slice(1, 0, 3);
  EXPECT_THROW(cols.view({12}), std::invalid_argument);
  EXPECT_EQ(cols.view({4, 3, 1}).shape(), (Shape{4, 3, 1}));
  Tensor stepped = t.slice(1, std::nullopt, std::nullopt, 2);
  EXPECT_EQ(stepped.view({2, 2, 3}).strides(), (Shape{12, 6, 2}));
}

TEST(TensorCore, UnsqueezeAndSqueeze) {
  Tensor t = iota({2, 3});
  EXPECT_EQ(t.unsqueeze(0).shape(), (Shape{1, 2, 3}));
  EXPECT_EQ(t.unsqueeze(-1).shape(), (Shape{2, 3, 1}));
  EXPECT_EQ(t.unsqueeze(1).unsqueeze(0).squeeze().shape(), (Shape{2, 3}));
  EXPECT_EQ(t.unsqueeze(1).squeeze(1).shape(), (Shape{2, 3}));
  EXPECT_EQ(t.squeeze(0).shape(), (Shape{2, 3}));
}

TEST(TensorCore, PermuteValidatesDims) {
  Tensor t = iota({2, 3, 4});
  EXPECT_EQ(t.permute({2, 0, 1}).shape(), (Shape{4, 2, 3}));
  EXPECT_THROW(t.permute({0, 1}), std::invalid_argument);
  EXPECT_THROW(t.permute({0, 1, 1}), std::invalid_argument);
}

TEST(Broadcast, ShapesFollowNumpyRules) {
  EXPECT_EQ(tf::broadcast_shapes({3, 1}, {1, 4}), (Shape{3, 4}));
  EXPECT_EQ(tf::broadcast_shapes({5}, {2, 1}), (Shape{2, 5}));
  EXPECT_EQ(tf::broadcast_shapes({}, {2, 3}), (Shape{2, 3}));
  EXPECT_EQ(tf::broadcast_shapes({8, 1, 6, 1}, {7, 1, 5}), (Shape{8, 7, 6, 5}));
  EXPECT_EQ(tf::broadcast_shapes({0, 3}, {1, 3}), (Shape{0, 3}));
  EXPECT_THROW(tf::broadcast_shapes({3}, {4}), std::invalid_argument);
}

TEST(Broadcast, ExpandUsesZeroStrides) {
  Tensor t = iota({3, 1});
  Tensor e = t.expand({2, 3, 4});
  EXPECT_EQ(e.strides(), (Shape{0, 1, 0}));
  EXPECT_TRUE(e.shares_storage_with(t));
  const auto values = flatten(e);
  EXPECT_EQ(values.size(), 24u);
  EXPECT_EQ(values[4], 1.0f);
  EXPECT_EQ(values[12 + 8], 2.0f);
  EXPECT_THROW(t.expand({3, 2, 4}), std::invalid_argument);
  EXPECT_THROW(t.expand({3}), std::invalid_argument);
}

TEST(TensorCore, EmptyTensorsAreSupported) {
  Tensor t = Tensor::zeros({0, 3});
  EXPECT_EQ(t.numel(), 0);
  EXPECT_TRUE(t.is_contiguous());
  EXPECT_EQ(t.clone().shape(), (Shape{0, 3}));
  EXPECT_EQ(t.reshape({3, 0}).shape(), (Shape{3, 0}));
}

TEST(TensorCore, ScalarTensor) {
  Tensor s = Tensor::full({}, 4.0);
  EXPECT_EQ(s.ndim(), 0);
  EXPECT_EQ(s.numel(), 1);
  EXPECT_EQ(*s.clone().data<float>(), 4.0f);
  EXPECT_EQ(s.view({1, 1}).shape(), (Shape{1, 1}));
}

TEST(TensorCore, ClonePreservesIntegerDtypes) {
  Tensor t = Tensor::full({2, 3}, 5, DType::Int32).transpose(0, 1);
  Tensor c = t.clone();
  EXPECT_EQ(c.dtype(), DType::Int32);
  EXPECT_EQ(c.data<std::int32_t>()[5], 5);
}

TEST(TensorCore, ArenaCountersObserveAllocations) {
  tf::Arena arena;
  {
    Tensor a = Tensor::empty({16, 16}, DType::Float32, arena);
    Tensor view = a.view({256});
    EXPECT_EQ(arena.stats().allocations, 1u);
  }
  EXPECT_EQ(arena.stats().bytes_in_use, 0u);
}

TEST(TensorCore, RequiresGradFlag) {
  Tensor t = Tensor::zeros({2});
  EXPECT_FALSE(t.requires_grad());
  t.set_requires_grad(true);
  Tensor alias = t;
  EXPECT_TRUE(alias.requires_grad());
  EXPECT_FALSE(t.view({2, 1}).requires_grad());
}
