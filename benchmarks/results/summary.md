**gemm_cpp** (Google Benchmark, `benchmarks/bench_gemm.cpp`)

| size | backend | time ms | GFLOPS |
|---|---|---|---|
| 256x256 | naive | 16.856 | 2.0 |
| 512x512 | naive | 130.032 | 2.1 |
| 1024x1024 | naive | 8867.800 | 0.2 |
| 2048x2048 | naive | 80973.500 | 0.2 |
| 256x256 | tiled | 1.750 | 19.2 |
| 512x512 | tiled | 14.261 | 18.8 |
| 1024x1024 | tiled | 121.786 | 17.7 |
| 2048x2048 | tiled | 1111.040 | 15.6 |
| 256x256 | simd_omp | 0.382 | 88.0 |
| 512x512 | simd_omp | 2.941 | 91.4 |
| 1024x1024 | simd_omp | 24.355 | 88.3 |
| 2048x2048 | simd_omp | 218.237 | 78.9 |

**gemm**

| size | variant | median ms | GFLOPS |
|---|---|---|---|
| 256x256 | tf_simd_omp | 0.401 | 83.7 |
| 256x256 | tf_naive | 18.414 | 1.8 |
| 256x256 | tf_tiled | 2.029 | 16.5 |
| 256x256 | numpy | 0.271 | 123.8 |
| 256x256 | torch | 0.282 | 119.2 |
| 512x512 | tf_simd_omp | 3.165 | 84.8 |
| 512x512 | tf_naive | 131.000 | 2.0 |
| 512x512 | tf_tiled | 16.839 | 15.9 |
| 512x512 | numpy | 2.297 | 116.8 |
| 512x512 | torch | 2.080 | 129.0 |
| 1024x1024 | tf_simd_omp | 29.806 | 72.0 |
| 1024x1024 | tf_tiled | 138.230 | 15.5 |
| 1024x1024 | numpy | 18.203 | 118.0 |
| 1024x1024 | torch | 16.451 | 130.5 |
| 2048x2048 | tf_simd_omp | 225.406 | 76.2 |
| 2048x2048 | tf_tiled | 1204.573 | 14.3 |
| 2048x2048 | numpy | 132.247 | 129.9 |
| 2048x2048 | torch | 130.793 | 131.4 |

**mlp**

| size | variant | median ms | p10 ms | p90 ms | max abs diff vs FP32 |
|---|---|---|---|---|---|
| batch=1 | tf_unfused | 0.120 | 0.114 | 0.167 | 0.000 |
| batch=1 | tf_fused | 0.099 | 0.087 | 0.134 | 0.000 |
| batch=1 | tf_int8 | 0.026 | 0.025 | 0.028 | 0.002 |
| batch=1 | numpy | 0.099 | 0.097 | 0.144 | 0.000 |
| batch=1 | torch | 0.142 | 0.125 | 0.208 | 0.000 |
| batch=32 | tf_unfused | 0.999 | 0.925 | 1.306 | 0.000 |
| batch=32 | tf_fused | 0.960 | 0.916 | 1.101 | 0.000 |
| batch=32 | tf_int8 | 0.413 | 0.378 | 0.548 | 0.005 |
| batch=32 | numpy | 0.753 | 0.649 | 0.860 | 0.000 |
| batch=32 | torch | 0.619 | 0.554 | 0.715 | 0.000 |
| batch=256 | tf_unfused | 4.943 | 4.586 | 5.208 | 0.000 |
| batch=256 | tf_fused | 4.525 | 4.362 | 5.035 | 0.000 |
| batch=256 | tf_int8 | 3.250 | 3.147 | 4.455 | 0.006 |
| batch=256 | numpy | 3.135 | 3.026 | 3.548 | 0.000 |
| batch=256 | torch | 2.829 | 2.744 | 2.915 | 0.000 |

**elementwise**

| size | variant | median ms | p10 ms | p90 ms |
|---|---|---|---|---|
| 256x256 | tf_unfused | 0.038 | 0.037 | 0.044 |
| 256x256 | tf_fused | 0.033 | 0.031 | 0.040 |
| 256x256 | numpy | 0.046 | 0.045 | 0.061 |
| 256x256 | torch | 0.047 | 0.045 | 0.073 |
| 1024x1024 | tf_unfused | 2.334 | 2.254 | 2.467 |
| 1024x1024 | tf_fused | 0.724 | 0.682 | 0.821 |
| 1024x1024 | numpy | 2.197 | 2.115 | 2.378 |
| 1024x1024 | torch | 2.442 | 2.246 | 2.691 |

**mnist_accuracy**

| size | variant | test accuracy | drop vs FP32 |
|---|---|---|---|
| fp32 | tf_fp32 | 0.9662 | 0.0000 |
| int8_per_channel | tf_int8 | 0.9664 | -0.0002 |
| int8_per_tensor | tf_int8 | 0.9669 | -0.0007 |

**minigpt**

| size | variant | median ms | val loss | val ppl | tokens/s |
|---|---|---|---|---|---|
| batch=8,T=64 | tf_fp32 | 34.360 | 1.687 | 5.402 | 14901.1 |
| batch=8,T=64 | tf_int8 | 37.424 | 1.688 | 5.407 | 13681.0 |
