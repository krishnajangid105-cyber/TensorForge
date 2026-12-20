#include <benchmark/benchmark.h>

#include <string>

#include "core/random.hpp"
#include "ops/gemm.hpp"

namespace {

using tf::ops::GemmBackend;

constexpr const char* kNames[] = {"naive", "tiled", "simd_omp"};

void BM_Gemm(benchmark::State& state) {
  const auto backend = static_cast<GemmBackend>(state.range(0));
  const std::int64_t n = state.range(1);
  tf::manual_seed(1);
  const tf::Tensor a = tf::randn({n, n});
  const tf::Tensor b = tf::randn({n, n});
  tf::Tensor c = tf::Tensor::empty({n, n});
  for (auto _ : state) {
    tf::ops::gemm(backend, n, n, n, a.data<float>(), n, b.data<float>(), n, c.data<float>(), n);
    benchmark::DoNotOptimize(c.data<float>());
    benchmark::ClobberMemory();
  }
  const double flops = 2.0 * static_cast<double>(n) * static_cast<double>(n) * static_cast<double>(n);
  state.counters["GFLOPS"] = benchmark::Counter(flops / 1e9, benchmark::Counter::kIsIterationInvariantRate);
  state.SetLabel(kNames[state.range(0)]);
}

// The naive kernel at 2048 takes seconds per call, so iteration counts are fixed
// per (backend, size) instead of letting the harness auto-tune them.
std::int64_t iterations_for(int backend, std::int64_t n) {
  if (backend == 0) return n <= 256 ? 20 : n <= 512 ? 5 : n <= 1024 ? 2 : 1;
  if (backend == 1) return n <= 512 ? 20 : n <= 1024 ? 8 : 3;
  return n <= 512 ? 200 : n <= 1024 ? 40 : 10;
}

void register_all() {
  for (int backend = 0; backend < 3; ++backend) {
    for (std::int64_t n : {256, 512, 1024, 2048}) {
      benchmark::RegisterBenchmark(("gemm/" + std::string(kNames[backend]) + "/" + std::to_string(n)).c_str(), BM_Gemm)
          ->Args({backend, n})
          ->Iterations(iterations_for(backend, n))
          ->Unit(benchmark::kMillisecond);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  register_all();
  benchmark::Initialize(&argc, argv);
  benchmark::RunSpecifiedBenchmarks();
  benchmark::Shutdown();
  return 0;
}
