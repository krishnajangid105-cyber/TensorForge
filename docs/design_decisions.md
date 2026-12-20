# Design decisions and trade-offs

## Strided views vs contiguous copies

Every shape operation (`transpose`, `permute`, `slice`, `select`, `expand`, `unsqueeze`,
`view`) returns a new `Tensor` over the same `Storage` with different strides. Nothing is
copied until an operation needs it.

*Benefits.* Transposed weights, sliced attention heads and broadcast operands cost no memory
or time. Backward passes use views freely (`W.T` in the gradient of a linear layer is just a
permutation). NumPy arrays are wrapped, and exported, without copies, including negative
strides.

*Costs.* Every kernel must accept arbitrary strides. The elementwise machinery solves this
once, generically (coalescing dimensions, specialised inner loops). The GEMM packs operands
with explicit row/column strides so a transposed matrix is read in place. Some kernels still
want unit-stride rows (the naive and tiled GEMM backends, `im2col`, LayerNorm) and call
`contiguous()`, which is free for already-contiguous tensors and one copy otherwise. A
non-contiguous layout can also silently make a kernel slower; the skinny-M GEMM path, for
example, only exists for two layout families and falls back to the packed kernel for others.

*A concrete data point.* Before the GEMM learned to read transposed operands, every eager
`Linear` forward cloned its transposed weight matrix. For the 784-512-512-10 MLP at batch
size 1 that copy cost more than the multiplication: in short quick-mode runs the eager
forward took 1.06 ms, 0.46 ms once packing became stride-aware, and 0.14 ms after the
packing-free skinny-M path was added (the full benchmark later measured 0.12 ms).

## `im2col` memory vs GEMM reuse

Convolution is lowered to a matrix product so that it reuses the heavily tuned GEMM kernel
and inherits its tiling, SIMD and threading. The price is memory traffic: the unfolded
matrix has `C*KH*KW*OH*OW` elements, i.e. roughly `KH*KW` times the input for stride 1.

Mitigations used here: only one image's columns exist at a time (a per-thread scratch
buffer), the backward pass recomputes `im2col` instead of saving it, and the weight
gradient uses a blocked transpose of the columns so that it is also a plain GEMM. A direct
or Winograd convolution would avoid the blow-up and win for large kernels or channel
counts, but would need its own tiling and a separate backward; for the 3x3 convolutions of
the MNIST CNN the GEMM path is competitive and far less code. Limitations: square stride and
padding only, no dilation or groups.

## Arena allocation

Training allocates and frees many short-lived tensors of repeating sizes. A size-class
free-list allocator over 4 MiB slabs makes the common case a vector pop, keeps blocks
32-byte aligned for AVX2, and gives exact counters that make memory behaviour *testable*
(fusion tests assert allocation counts; autograd tests assert that graphs are freed).

Trade-offs: power-of-two classes waste up to 2x on a block; pooled memory is never returned
to the OS until the arena is destroyed (the global arena is intentionally leaked so static
tensors can still release their blocks at exit); blocks above 256 KiB bypass the pool and
use `aligned_alloc`/`free`. I measured whether that last case hurts training throughput by
forcing glibc to keep large blocks resident; throughput did not change (6.7-7.0K tokens/s
either way), so the pool was left alone. The arena takes a mutex per call, which is fine for
the single-threaded Python driver but would need per-thread caches if kernels allocated from
parallel regions (they do not: all scratch inside parallel regions uses thread-local
`std::vector`s).

## Fusion limits

Fusion removes memory traffic and allocations, but only where it is both legal and
profitable, so the passes are deliberately conservative.

*Elementwise chains.* A producer joins a group only if it is elementwise, has exactly one
consumer (counted over distinct consumers, so `x*x` still fuses), is not a graph output and
has the same shape as the group's root. The same-shape rule guarantees no value is recomputed
for every element of a broadcast. Groups are capped at 4 external inputs and 16 steps so the
kernel can keep its working set in registers and a few KiB of stack tiles. Larger
expressions simply become several fused kernels. The kernel evaluates in blocks of 256
elements, so intermediates live in L1 and never reach memory.

*MatMul + bias + activation.* Only 2-D products with a row-vector bias (length N) and a
ReLU, GELU, SiLU or tanh epilogue are fused. A matmul whose output has another consumer, a
column-shaped bias, or batched operands stays unfused (still correct, covered by tests). The
epilogue runs per output tile after the last K-block, which is the only point where the value
is final.

*Whole-program limits.* The compiler is inference-oriented: no autograd history is recorded
in a compiled call; captured tensors (weights) are frozen as constants at trace time, which is
what enables folding of `W.T` but means later in-place weight updates are not seen; Python
control flow runs once at trace time; shapes are static (each input signature gets its own
graph). Unsupported ops (e.g. convolution, LayerNorm, indexing) raise instead of
mis-compiling. The measured effect matches the design: a 3.2x speedup for an elementwise
chain on 1024x1024 data, but only 1.04-1.21x for an MLP, whose time is dominated by GEMM.

## Other decisions worth knowing

* **Tracing through `record()`.** Rather than introducing proxy tensor types, the one
  function every differentiable op already calls also reports (name, inputs, output,
  attributes) to an optional hook. This lets unmodified `nn` code be compiled; the cost is
  a string-to-op table that must be kept in sync with the op set (the compiler tests exercise the supported ops, and unsupported ones are tested to fail loudly).
* **One output per autograd node.** Every op in the library has one result, which keeps the
  engine's buffers and topological bookkeeping trivial.
* **Gradchecks in float32.** The runtime is float32-only, so a central difference with
  `eps = 1e-4` cannot beat roughly `2 ulp(output) * |w| / (2 eps)`. The gradcheck therefore
  reduces the loss in float64, uses the realised step, and adds that noise floor to the
  `atol = 1e-3` tolerance. I validated the check by injecting realistic bugs (dropped term,
  wrong sign, missing 1/N, ignored ties): all were caught. It is not sensitive to errors
  under about 2% of a gradient of ordinary size; analytic cross-checks against PyTorch cover
  that gap for the layers.
* **INT8 scheme.** Weights are quantized once (per channel by default), activations
  dynamically per call and per tensor; there is no calibration set. The VNNI instruction needs
  an unsigned operand, so the kernel feeds it `|a|` and `sign(b, a)`, which is exact because
  codes are limited to [-127, 127] (so negation never overflows). INT8 is faster than FP32
  here only when K is large enough to amortise fixed per-output costs: in a sweep at M=256,
  N=512 it was 0.7-0.9x of FP32 at K = 33-100 and 1.5-1.6x at K >= 512 (the crossover lies in
  between and was not pinned down).
* **No NumPy in the runtime.** Kernels, optimizers, data loading (MNIST parsing,
  tokenizing, batch gathering), sampling, checkpointing and the compiler are implemented in
  C++ or the standard library, so the reference comparisons in the tests are independent of
  the code under test.
