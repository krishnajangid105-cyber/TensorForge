# Architecture

TensorForge is a small deep-learning stack written from scratch in C++20 with a thin
pybind11 layer on top. NumPy and PyTorch appear only in tests and benchmarks (as
ground-truth references) and as an optional interchange format; no kernel, autograd
rule, optimizer, fusion pass or quantizer calls into either.

```mermaid
flowchart TB
    subgraph PY["python/tensorforge"]
        nn["nn.py<br/>Module, Linear, Conv2D, LayerNorm,<br/>MultiHeadAttention, CrossEntropyLoss"]
        optim["optim.py<br/>SGD, AdamW, clip_grad_norm_"]
        data["data.py<br/>Dataset, DataLoader, MNIST, CharTokenizer"]
        models["models.py<br/>MiniGPT"]
        comp["compiler.py<br/>compile, trace"]
        quant["quant.py<br/>QuantizedLinear, quantize_model"]
    end
    BIND["csrc/bindings.cpp<br/>pybind11 module _tensorforge"]
    subgraph CPP["csrc (C++20)"]
        AG["autograd/<br/>engine, differentiable functions"]
        OPS["ops/<br/>elementwise, gemm, conv2d, fused,<br/>quant, index, normalization, optim"]
        IR["compiler/<br/>IR, tracer, fusion passes, executor"]
        CORE["core/<br/>Arena, Storage, Tensor, random"]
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
    AG --> CORE
```

## Memory and tensors (`csrc/core`)

* **Arena** (`arena.hpp`) hands out 32-byte-aligned blocks. Requests up to 256 KiB are
  rounded to a power-of-two size class (64 B ... 256 KiB), carved from 4 MiB slabs and
  recycled through per-class free lists. Larger requests fall back to `aligned_alloc`.
  It keeps counters (allocations, reuse hits, heap fallbacks, bytes in use, peak) that the
  tests use to prove, for example, that a fused graph allocates one tensor per fused node
  and that a finished backward pass releases its whole graph.
* **Storage** is a reference-counted buffer that either owns arena memory or borrows an
  external buffer (a NumPy array) with a release callback. Borrowed storage is never
  assumed to be aligned: kernels use unaligned loads.
* **Tensor** is a cheap handle to a strided view: `shape`, `strides` (signed, in
  elements), `offset`, `dtype` (float32, int32, int8), `requires_grad`, plus autograd
  state. `view`, `transpose`, `permute`, `slice` (including negative steps), `select`,
  `unsqueeze`, `squeeze` and `expand` (stride-0 broadcasting) never copy; `contiguous`
  and `reshape` copy only when the layout forces it. `view` uses PyTorch's stride
  compatibility algorithm, so a view of a sliced or transposed tensor works exactly when
  it can be expressed with strides.
* `from_numpy` wraps any strided NumPy buffer without copying (read-only arrays are
  copied so that a write cannot fault); `numpy()` exports the same memory back, kept alive
  by a capsule holding the storage reference.

## Kernels (`csrc/ops`)

* **Elementwise and reductions** share one iteration scheme (`strided_loop.hpp`): drop
  unit dimensions, merge dimensions that are jointly contiguous for every operand, then walk
  innermost rows with specialised loops for contiguous, scalar-broadcast and gathered
  operands. Large tensors are split across OpenMP threads. Reductions are written as strided
  stores with output stride 0 along reduced axes, so the input is always read in memory
  order whatever the axis.
* **GEMM** (`gemm.cpp`) has three backends: `naive` (three loops), `tiled` (64x64x64
  blocking with i-k-j order) and `simd_omp`, a BLIS-style design: operands are packed into
  6-row and 16-column panels, a 6x16 AVX2/FMA micro-kernel keeps 12 accumulators in
  registers, blocking is MC=96, KC=256, NC=512, and the M-blocks run in an OpenMP loop. A
  scalar micro-kernel is compiled when AVX2/FMA are unavailable. Packing is stride-aware, so
  transposed operands are read in place. Products with M <= 8 skip packing entirely and
  stream B once. A fused **epilogue** (bias + activation) is applied to each output tile
  right after its last K-block, while the tile is still in cache.
* **Conv2D** (`conv2d.cpp`) unfolds each image with `im2col` into a `[C*KH*KW, OH*OW]`
  matrix and multiplies by the `[O, C*KH*KW]` weight matrix with the GEMM kernel.
  Backward is a GEMM with the transposed weights followed by `col2im` (input gradient) and a
  GEMM with the transposed columns (weight gradient). Max pooling stores argmax indices for
  the backward scatter.
* **Fused kernels** (`fused.cpp`) implement the targets of the fusion passes (below).
* **Quantization** (`quant.cpp`) and the remaining helpers (`index.cpp`, `normalization.cpp`,
  `optim.cpp`) are described in their own sections.

## Autograd (`csrc/autograd`)

Reverse-mode automatic differentiation over a dynamic graph.

* Every differentiable op calls `record(out, name, inputs, saved, backward_fn)`. When grad
  mode is on and some input requires grad, this attaches a `FunctionNode` holding the saved
  tensors and a closure that maps the output gradient to input gradients. Every op has one
  output, so a node receives one gradient and returns one per input (undefined where an
  input needs none). Saved outputs are stored as detached aliases so a node never
  references the tensor that owns it.
* `Edge`s link each node to the producers of its inputs; leaves get an `AccumulateGrad`
  node created lazily and referenced weakly by the leaf.
* `backward` counts incoming edges with a depth-first sweep, then executes nodes in
  topological order (Kahn's algorithm), summing the gradients that arrive from different
  consumers. Saved tensors are released after each node unless `retain_graph` is set; a
  second backward through a released node raises.
* Backward rules exist for all elementwise ops, reductions (max splits ties evenly), matmul
  (including batch broadcasting), every view op, softmax, log-softmax, a log-sum-exp based
  cross-entropy, Conv2D, max pooling, embedding and LayerNorm.
* `no_grad()` is a thread-local flag exposed as a Python context manager and decorator.

## Compiler (`csrc/compiler`)

1. **Trace.** `Tracer` installs a thread-local hook that `record()` calls for every op, so
   ordinary eager code (including `nn` modules) can be captured without special tensor types.
   Tensors that were neither registered inputs nor produced during the trace become
   constants. Ops outside the supported set raise a clear error instead of being silently
   mis-traced.
2. **IR.** A `Graph` is a list of nodes in topological order; each node defines one value
   (identified by its index) with a shape, dtype, input list and a few attributes.
3. **Passes** (`optimize`): simplify (collapse reshape-of-reshape, drop identity views),
   constant folding (e.g. pre-transposed weights are materialised once), dead-code
   elimination, `MatMul + Bias + Activation` fusion, elementwise chain fusion, final DCE.
4. **Execute.** The executor walks the graph, calls the same kernels as eager mode, and
   releases every intermediate right after its last use.

## Quantization (`quant.cpp`, `quant.py`)

Symmetric INT8 with `scale = max|x| / 127` and codes clamped to [-127, 127], per tensor or
per channel. The INT8 matmul consumes weights in `[N, K]` layout (which is exactly how
`Linear` stores them), accumulates in int32 and dequantizes to float32 with optional bias.
Three kernel variants are selected at compile time: an AVX-VNNI/AVX512-VNNI path, an AVX2
`madd` path and a scalar path; all are bit-exact against the same integer reference.
`quantize_model` returns a copy of a model with every registered `Linear` (including the
projections inside `MultiHeadAttention`) replaced by `QuantizedLinear`.

## Python layer

`nn.py`, `optim.py`, `data.py`, `models.py` and `quant.py` are thin: they build on the
bound ops and hold no numerical code. Parameters are leaf tensors flagged by `Parameter`;
`Module` discovers them (and child modules) through attribute assignment. Optimizer updates
run as fused in-place C++ loops. `from_numpy`/`numpy()` and the `tf.tensor()` convenience
wrapper are the only places NumPy is involved, and the latter imports it lazily.

## Build and test layout

`CMakeLists.txt` builds a static `tf_core` library, the GoogleTest binary, the optional
Google Benchmark binary and the `_tensorforge` extension (copied next to the Python
package for development). `TF_SANITIZE=ON` adds AddressSanitizer and UBSan; `TF_NATIVE=OFF`
drops `-march=native`. `pyproject.toml` builds a wheel with scikit-build-core.

Verification layers: GoogleTest unit tests; pytest parity tests against NumPy (`atol=1e-5`)
and PyTorch (forward outputs and parameter gradients); central finite-difference gradchecks
for every differentiable op; sanitizer runs; runs with 4 OpenMP threads; and builds that
force the AVX2-only and pure-scalar kernel paths.
