# TensorForge

[![CI](https://github.com/krishnajangid105-cyber/TensorForge/actions/workflows/ci.yml/badge.svg)](https://github.com/krishnajangid105-cyber/TensorForge/actions/workflows/ci.yml)

A C++20/SIMD automatic-differentiation engine and operator-fusing mini deep-learning
compiler with Python bindings (pybind11). Tensor storage, kernels, autograd, the fusion
compiler, INT8 quantization, optimizers, data loading and sampling are implemented from
scratch; NumPy and PyTorch are used only in tests and benchmarks as ground-truth references.

## Highlights

* **Strided tensors** over an aligned arena allocator: zero-copy `view`, `transpose`,
  `permute`, `slice` (negative steps too), `select`, broadcasting, and zero-copy NumPy interop.
* **Hardware-aware GEMM** with three backends (`naive`, `tiled`, and an AVX2/FMA +
  OpenMP BLIS-style kernel with packing, a 6x16 micro-kernel, a fused bias/activation tile
  epilogue and a skinny-M path).
* **Reverse-mode autograd** with topological backward, gradient accumulation, `no_grad()`,
  and finite-difference gradchecks for every differentiable op.
* **Neural-network layers**: `im2col` Conv2D, MaxPool2D, Embedding, LayerNorm, causal
  MultiHeadAttention, CrossEntropyLoss; SGD (momentum) and AdamW.
* **Tracing compiler** (`@tensorforge.compile`): IR, constant folding, dead-code elimination,
  `MatMul+Bias+Activation` epilogue fusion and single-pass elementwise-chain fusion.
* **Symmetric INT8 post-training quantization** (per tensor / per channel) with an
  int32-accumulating matmul (VNNI, AVX2 and scalar paths) and `quantize_model()`.
* **Examples**: MNIST (CNN/MLP) and a ~0.8M-parameter character-level Mini-GPT.
* **Verification**: 64 GoogleTest tests and 914 pytest tests (parity with NumPy and PyTorch,
  gradchecks, sanitizers, multithreaded runs, forced-ISA fallback builds).

## Architecture

```mermaid
flowchart TB
    subgraph PY["python/tensorforge"]
        nn["nn.py<br/>Module, Linear, Conv2D, LayerNorm,<br/>MultiHeadAttention, CrossEntropyLoss"]
        optim["optim.py<br/>SGD, AdamW"]
        data["data.py<br/>Dataset, DataLoader"]
        models["models.py<br/>MiniGPT"]
        comp["compiler.py<br/>compile, trace"]
        quant["quant.py<br/>quantize_model"]
    end
    BIND["csrc/bindings.cpp (pybind11)"]
    subgraph CPP["csrc (C++20)"]
        AG["autograd<br/>engine + differentiable ops"]
        OPS["ops<br/>elementwise, GEMM, conv2d,<br/>fused, quant, index, optim"]
        IR["compiler<br/>IR, tracer, fusion passes"]
        CORE["core<br/>Arena, Storage, Tensor"]
    end
    nn --> BIND
    optim --> BIND
    data --> BIND
    models --> nn
    comp --> BIND
    quant --> BIND
    BIND --> AG
    BIND --> IR
    AG --> OPS
    IR --> OPS
    OPS --> CORE
```

More detail in [`docs/architecture.md`](docs/architecture.md); the trade-offs (strided views vs
copies, `im2col` memory vs GEMM reuse, arena allocation, fusion limits) are in
[`docs/design_decisions.md`](docs/design_decisions.md).

## Quickstart

Requirements: a C++20 compiler (tested with GCC 13), CMake >= 3.20, Ninja, Python >= 3.11,
GoogleTest (and Google Benchmark for `bench_gemm`; both are fetched automatically if not installed).

```bash
sudo apt-get install -y cmake ninja-build libgtest-dev libbenchmark-dev python3-dev
pip install numpy pybind11 scikit-build-core pytest matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cpu   # tests/benchmarks only

# development build: compiles the C++ tests and drops the extension next to python/tensorforge
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# or build an installable wheel
pip install .
```

The default build uses `-O3 -march=native -fopenmp`, so a binary is tied to the CPU it was
built on (use `-DTF_NATIVE=OFF` for a portable but much slower scalar build). Docker:
`docker build -t tensorforge .` then `docker run --rm tensorforge`.

### Usage

```python
import tensorforge as tf

x = tf.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
y = (x * x).sum()            # records a graph
y.backward()
print(x.grad.numpy().tolist())            # [[2.0, 4.0], [6.0, 8.0]]
v = x.T[::-1]                # zero-copy strided view
print(v.shares_storage_with(x), v.shape)  # True (2, 2)
```

```python
import tensorforge as tf
from tensorforge import nn, optim
from tensorforge.data import DataLoader, synthetic_mnist

tf.manual_seed(0)
train, test = synthetic_mnist(512, 128)      # offline MNIST-shaped data; see data.load_mnist for the real thing
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
opt, loss_fn = optim.AdamW(model.parameters(), lr=2e-3), nn.CrossEntropyLoss()
for epoch in range(2):
    for xb, yb in DataLoader(train, 64, shuffle=True):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()

# trace the model into an IR graph, fuse MatMul+Bias+ReLU, and run it
fast = tf.compile(lambda t: model(t))
xt, yt = test.batch(slice(0, 16))
out = fast(xt)
print(fast.graph.op_counts())    # {'constant': 4, 'fused_matmul': 2, 'input': 1, 'reshape': 1}

# symmetric INT8 post-training quantization of every Linear layer
qmodel = tf.quantize_model(model)
with tf.no_grad():
    print(tf.count_equal(tf.argmax(qmodel(xt)), yt), "/ 16 correct")
```

### Examples

```bash
python examples/train_mnist.py --synthetic            # offline smoke test (seconds)
python examples/train_mnist.py --epochs 2             # downloads MNIST, trains a CNN
python examples/train_minigpt.py --quick --generate 200       # bundled 60 KB TinyShakespeare sample
python examples/train_minigpt.py --download --steps 1200 --generate 400   # full corpus
```

## Tests

```bash
ctest --test-dir build --output-on-failure           # 64 GoogleTest tests
python -m pytest -q                                   # 914 pytest tests (NumPy/PyTorch parity, gradchecks, examples)

# AddressSanitizer + UBSan
cmake -S . -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTF_SANITIZE=ON -DTF_BUILD_PYTHON=OFF
cmake --build build-asan && ctest --test-dir build-asan --output-on-failure

# exercise the parallel code paths and the portable kernel fallbacks
OMP_NUM_THREADS=4 ctest --test-dir build
cmake -S . -B build-avx2 -G Ninja -DTF_NATIVE=OFF -DCMAKE_CXX_FLAGS="-mavx2 -mfma" -DTF_BUILD_PYTHON=OFF
cmake -S . -B build-scalar -G Ninja -DTF_NATIVE=OFF -DTF_BUILD_PYTHON=OFF
```

All of the above pass at the commit this README ships in (the sanitizer, 4-thread, AVX2-only and
scalar configurations were run for the C++ suite). The finite-difference gradchecks use `eps=1e-4`,
`atol=1e-3` plus a float32 noise-floor term explained in
[`docs/design_decisions.md`](docs/design_decisions.md).

## Benchmarks

All numbers below were produced by the scripts in this repository on **one machine**:
Intel Xeon @ 2.10 GHz, 1 logical core, AVX2/FMA/AVX-512 incl. VNNI; Python 3.12.3, NumPy 2.5.4, PyTorch 2.16.0 (CPU, 1 thread); see `benchmarks/results/machine.json`. The benchmark machine has a **single logical core**, so OpenMP multi-core scaling is *not*
measured here, and it is a shared cloud VM: repeated runs of the same kernel moved by roughly +/-20%
(the SIMD GEMM measured 76-105 GFLOPS across sessions), so treat ratios inside that band as ties.
Medians over at least 5 samples (usually hundreds); p10/p90 and every raw sample are in
[`benchmarks/results/`](benchmarks/results).

### GEMM (single precision)

![C++ GEMM](benchmarks/results/gemm_cpp_gflops.png)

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

Python-side comparison with the libraries a user would reach for (same machine, same session as the
other Python tables; NumPy and PyTorch both use an optimized BLAS):

![GEMM vs NumPy and PyTorch](benchmarks/results/gemm_gflops.png)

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

* The SIMD kernel is 44x (256-512) to 370x (1024-2048) faster than the naive loops and 4.6-5.1x
  faster than the cache-blocked (compiler-vectorised) version. The naive kernel drops about 10x at 1024+,
  most likely from cache conflicts on its column-wise reads of `B` at power-of-two strides (I did not
  profile it to confirm).
* It reaches **55-73% of the throughput of NumPy/PyTorch (OpenBLAS)**; it does not beat them.

### Fusion: unfused vs fused vs INT8 vs NumPy vs PyTorch

![MLP latency](benchmarks/results/mlp_latency.png)

MLP 784-512-512-10 inference. `tf_unfused` is eager mode under `no_grad`, `tf_fused` is
`tf.compile`, `tf_int8` is `tf.quantize_model`. PyTorch and NumPy run the same weights.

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

![Elementwise chain](benchmarks/results/elementwise_latency.png)

`relu(a*b + a)*2 - b`:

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

* **Elementwise fusion is a clear win once data leaves cache:** 3.2x faster than unfused TensorForge on
  1024x1024 (and 3.0-3.4x faster than NumPy/PyTorch, which materialise every intermediate); at 256x256
  (cache-resident) it is only 1.14x.
* **MLP fusion is modest, 1.04-1.21x**, because the time is dominated by the GEMMs; the epilogue only
  removes the bias/activation passes and the intermediate allocations (for a 3-layer MLP, 3 allocations
  instead of 8 per forward, asserted in the tests).
* At batch 1 the fused MLP matches NumPy and is 1.4x faster than PyTorch; at batch 32/256 the BLAS-backed
  libraries are faster (PyTorch is 1.55-1.6x faster than `tf_fused` at both).

### INT8 quantization

| size | variant | test accuracy | drop vs FP32 |
|---|---|---|---|
| fp32 | tf_fp32 | 0.9662 | 0.0000 |
| int8_per_channel | tf_int8 | 0.9664 | -0.0002 |
| int8_per_tensor | tf_int8 | 0.9669 | -0.0007 |

(784-128-10 MLP trained for 2 epochs on real MNIST, evaluated on the 10,000 test images.)

* Accuracy is unchanged within noise for this model. Quantizing the Mini-GPT's linear layers
  (their weights become 4.0x smaller: 3.18 MB to 0.79 MB) changed validation loss from 1.6868 to 1.6876.
* Latency: for the MLP, INT8 is 4.7x / 2.4x / 1.5x faster than TensorForge FP32 at batch 1 / 32 / 256 and
  5.5x / 1.5x faster than PyTorch FP32 at batch 1 / 32, but **0.87x (slower) than PyTorch at batch 256**.
* **No latency win for the Mini-GPT**: 37.4 ms vs 34.4 ms for FP32 (0.92x). Its layers have K = 128-512
  and attention, LayerNorm and embeddings dominate. In a K sweep (M=256, N=512) INT8 was 0.7-0.9x of FP32
  at K = 33-100 and 1.5-1.6x at K >= 512.
* The INT8 kernel's best path needs a CPU with VNNI (this machine has it); on AVX2-only or scalar CPUs
  it is correct (bit-exact in the tests) but slower.

### Mini-GPT

A decoder-only character-level Transformer (4 layers, 4 heads, 128-dim, context 64): **818,176
parameters**, trained for 1,200 steps (batch 32 x 64 tokens = 2.46M tokens) on the full TinyShakespeare
corpus with AdamW (lr 3e-3, warmup + cosine decay, gradient clipping 1.0).

![Mini-GPT training](benchmarks/results/minigpt_training.png)

* Validation loss fell from 2.52 (step 100, the first logged evaluation) to **1.68 nats/char** (perplexity about 5.4) at step 1,200.
* Training throughput was **4.6K-6.0K tokens/s** on the single core (about 8 minutes in total); see
  [`minigpt_train_log.csv`](benchmarks/results/minigpt_train_log.csv).
* FP32 forward pass (batch 8 x 64 tokens): 34.4 ms, about 14.9K tokens/s.

| size | variant | median ms | val loss | val ppl | tokens/s |
|---|---|---|---|---|---|
| batch=8,T=64 | tf_fp32 | 34.360 | 1.687 | 5.402 | 14901.1 |
| batch=8,T=64 | tf_int8 | 37.424 | 1.688 | 5.407 | 13681.0 |

A sample (temperature 0.8) is in [`benchmarks/results/minigpt_sample.txt`](benchmarks/results/minigpt_sample.txt);
it reads like Shakespeare-shaped text with invented words, as expected for a model this small.
On real MNIST the example CNN (9,098 parameters) reaches **97.75% after one epoch and 98.31% after two**
(about 12 s per epoch; [`mnist_cnn_log.txt`](benchmarks/results/mnist_cnn_log.txt)).

### Reproducing

```bash
./build/bench_gemm --benchmark_out=benchmarks/results/gemm.csv --benchmark_out_format=csv
python examples/train_minigpt.py --download --steps 1200 --checkpoint /tmp/minigpt.ckpt \
       --log benchmarks/results/minigpt_train_log.csv      # add --time-budget 250 and --resume to split long runs
python benchmarks/bench_vs_pytorch.py --checkpoint /tmp/minigpt.ckpt --text data/tinyshakespeare.txt
python benchmarks/bench_vs_pytorch.py --replot       # redraw charts/tables from the saved CSVs
python benchmarks/bench_vs_pytorch.py --quick --out /tmp/bench-smoke   # seconds; what CI runs
```

## Project layout

```
csrc/core        arena allocator, storage, strided tensor, PRNG
csrc/ops         elementwise/reductions, GEMM, conv2d/pool, fused kernels, INT8, indexing, LayerNorm, optimizers
csrc/autograd    engine (topological backward) and differentiable functions
csrc/compiler    IR, tracer, constant folding, DCE, fusion passes, executor
csrc/bindings.cpp  pybind11 module _tensorforge
python/tensorforge nn, optim, data, models, compiler, quant, serialization
tests/cpp, tests/python   GoogleTest and pytest suites
examples/        train_mnist.py, train_minigpt.py (+ bundled TinyShakespeare sample)
benchmarks/      bench_gemm.cpp, bench_vs_pytorch.py, results/ (CSVs, PNGs, logs)
docs/            architecture.md, design_decisions.md
```

## Current limitations

* **Scale and speed.** Float32 only, CPU only. The GEMM reaches roughly 55-73% of OpenBLAS and has no
  AVX-512 kernel; PyTorch and NumPy are faster for batched MLP inference. Multi-core scaling is
  implemented with OpenMP but was never measured (the benchmark VM has one core), and the arena takes a
  global lock per allocation.
* **Autograd.** No higher-order gradients, no in-place ops with version checking, no dropout, no mixed
  precision. LayerNorm and attention are correct but not fused kernels.
* **Conv.** `im2col` memory blow-up (see design notes); square stride/padding only, no dilation or
  groups; max pooling without padding.
* **Compiler.** Inference-only and forward-only; captured weights are frozen at trace time; static shapes
  (one graph per input signature); a limited op set (no convolution, LayerNorm, embedding or indexing
  yet, which raise a clear error); matmul fusion needs 2-D operands and a row-vector bias; elementwise
  groups are capped at 4 inputs / 16 steps; Python control flow is evaluated once at trace time.
* **INT8.** Dynamic per-tensor activation quantization, no calibration or static quantization, no INT8
  convolution, inference only, and slower than FP32 for small K or without VNNI. The wheel and
  Docker image are built with `-march=native` and are not portable across CPU generations.
* **Mini-GPT.** Character-level, small, no dropout; generated text is only loosely coherent. Training was
  done on the full corpus; the repository bundles a 60 KB sample so the example runs offline.
* **Benchmarks.** One shared single-core VM, medians of wall-clock samples, +/-20% run-to-run noise. The
  `libbenchmark` from apt that I used is a debug build (it prints a warning); it only affects harness
  overhead, which is negligible against millisecond kernels.
* **Not verified in this environment.** The Dockerfile was not built (no Docker daemon) and the GitHub
  Actions workflow was not executed; I replayed their exact commands (configure, build, ctest, pytest,
  smoke tests, sanitizer build, `pip install .`) on a pristine copy of the tree instead.

## Data attribution

`examples/data/tinyshakespeare_sample.txt` is an excerpt of the public-domain TinyShakespeare corpus
distributed with Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn). MNIST is downloaded
at run time from public mirrors.
