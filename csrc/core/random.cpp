#include "core/random.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace tf {

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
  std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

class Xoshiro256 {
 public:
  explicit Xoshiro256(std::uint64_t seed) { reseed(seed); }

  void reseed(std::uint64_t seed) {
    for (auto& word : state_) word = splitmix64(seed);
  }

  std::uint64_t next() {
    const std::uint64_t result = rotl(state_[1] * 5, 7) * 9;
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = rotl(state_[3], 45);
    return result;
  }

  // 24 random bits give every float in [0, 1) with a step of 2^-24.
  float uniform() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }

 private:
  std::array<std::uint64_t, 4> state_{};
};

Xoshiro256& generator() {
  static Xoshiro256 gen(0x5DEECE66DULL);
  return gen;
}

}  // namespace

void manual_seed(std::uint64_t seed) { generator().reseed(seed); }

Tensor rand(const Shape& shape) {
  Tensor t = Tensor::empty(shape);
  float* p = t.data<float>();
  for (std::int64_t i = 0; i < t.numel(); ++i) p[i] = generator().uniform();
  return t;
}

Tensor randn(const Shape& shape) {
  Tensor t = Tensor::empty(shape);
  float* p = t.data<float>();
  const std::int64_t n = t.numel();
  for (std::int64_t i = 0; i < n; i += 2) {
    // Box-Muller; 1 - u keeps the logarithm argument in (0, 1].
    const float u1 = 1.0f - generator().uniform();
    const float u2 = generator().uniform();
    const float radius = std::sqrt(-2.0f * std::log(u1));
    const float angle = 2.0f * std::numbers::pi_v<float> * u2;
    p[i] = radius * std::cos(angle);
    if (i + 1 < n) p[i + 1] = radius * std::sin(angle);
  }
  return t;
}

Tensor randint(std::int32_t low, std::int32_t high, const Shape& shape) {
  if (low >= high) throw std::invalid_argument("randint requires low < high");
  Tensor t = Tensor::empty(shape, DType::Int32);
  std::int32_t* p = t.data<std::int32_t>();
  const auto range = static_cast<std::uint64_t>(static_cast<std::int64_t>(high) - low);
  for (std::int64_t i = 0; i < t.numel(); ++i) {
    p[i] = static_cast<std::int32_t>(low + static_cast<std::int64_t>(generator().next() % range));
  }
  return t;
}

Tensor randperm(std::int64_t n) {
  if (n < 0) throw std::invalid_argument("randperm requires n >= 0");
  Tensor t = Tensor::empty({n}, DType::Int32);
  std::int32_t* p = t.data<std::int32_t>();
  std::iota(p, p + n, 0);
  for (std::int64_t i = n - 1; i > 0; --i) {
    const auto j = static_cast<std::int64_t>(generator().next() % static_cast<std::uint64_t>(i + 1));
    std::swap(p[i], p[j]);
  }
  return t;
}

Tensor multinomial(const Tensor& weights) {
  if (weights.dtype() != DType::Float32 || weights.ndim() != 2 || weights.size(1) == 0) {
    throw std::invalid_argument("multinomial expects a non-empty float32 [rows, V] tensor");
  }
  const Tensor w = weights.contiguous();
  const std::int64_t rows = w.size(0);
  const std::int64_t v = w.size(1);
  Tensor out = Tensor::empty({rows}, DType::Int32);
  for (std::int64_t r = 0; r < rows; ++r) {
    const float* row = w.data<float>() + r * v;
    double total = 0.0;
    for (std::int64_t j = 0; j < v; ++j) {
      if (!(row[j] >= 0.0f)) throw std::invalid_argument("multinomial weights must be non-negative and finite");
      total += row[j];
    }
    if (!(total > 0.0)) throw std::invalid_argument("multinomial row has zero total weight");
    const double target = static_cast<double>(generator().uniform()) * total;
    double cumulative = 0.0;
    std::int64_t pick = v - 1;
    for (std::int64_t j = 0; j < v; ++j) {
      cumulative += row[j];
      if (target < cumulative) {
        pick = j;
        break;
      }
    }
    out.data<std::int32_t>()[r] = static_cast<std::int32_t>(pick);
  }
  return out;
}

}  // namespace tf
