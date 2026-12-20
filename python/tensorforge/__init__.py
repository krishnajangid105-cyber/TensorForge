from __future__ import annotations

import functools

from ._tensorforge import (
    DType,
    GemmBackend,
    Graph,
    Tensor,
    Tracer,
    add,
    arange,
    cat,
    from_bytes,
    gather_windows,
    multinomial,
    adamw_step,
    argmax,
    count_equal,
    causal_mask,
    conv2d,
    dequantize,
    int8_matmul,
    qmatmul,
    quantize,
    quantized_linear,
    embedding,
    from_u8,
    index_select,
    layer_norm,
    manual_seed,
    max_pool2d,
    rand,
    randint,
    randn,
    randperm,
    sgd_step,
    arena_stats,
    broadcast_shapes,
    cross_entropy,
    div,
    empty,
    exp,
    from_numpy,
    full,
    gelu,
    is_grad_enabled,
    log,
    log_softmax,
    matmul,
    max,
    mean,
    mul,
    ones,
    relu,
    reset_arena_counters,
    set_grad_enabled,
    silu,
    softmax,
    sub,
    sum,
    tanh,
    zeros,
)

__version__ = "0.1.0"

float32 = DType.float32
int32 = DType.int32
int8 = DType.int8


class no_grad:
    """Disable graph recording inside a ``with`` block or when used as a decorator."""

    def __enter__(self):
        self._previous = is_grad_enabled()
        set_grad_enabled(False)

    def __exit__(self, *exc):
        set_grad_enabled(self._previous)
        return False

    def __call__(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with no_grad():
                return fn(*args, **kwargs)

        return wrapper


def tensor(data, dtype: DType = float32, requires_grad: bool = False) -> Tensor:
    """Build a tensor from array-like data; float32 ndarrays are shared, not copied.

    This convenience wrapper is the only place the package uses NumPy; it is
    imported lazily so the compute paths never depend on it.
    """
    import numpy as np

    np_dtype = {float32: np.float32, int32: np.int32, int8: np.int8}[dtype]
    t = from_numpy(np.asarray(data, dtype=np_dtype))
    t.requires_grad = requires_grad
    return t


from . import data, models, nn, optim  # noqa: E402
from .serialization import load, save  # noqa: E402
from .quant import QuantizedLinear, quantize_model  # noqa: E402
from .compiler import CompiledFunction, compile, trace  # noqa: E402

__all__ = [
    "DType",
    "GemmBackend",
    "Graph",
    "Tensor",
    "Tracer",
    "add",
    "arange",
    "cat",
    "from_bytes",
    "gather_windows",
    "multinomial",
    "adamw_step",
    "argmax",
    "count_equal",
    "causal_mask",
    "conv2d",
    "dequantize",
    "int8_matmul",
    "qmatmul",
    "quantize",
    "quantized_linear",
    "embedding",
    "from_u8",
    "index_select",
    "layer_norm",
    "manual_seed",
    "max_pool2d",
    "rand",
    "randint",
    "randn",
    "randperm",
    "sgd_step",
    "arena_stats",
    "broadcast_shapes",
    "cross_entropy",
    "div",
    "empty",
    "exp",
    "float32",
    "from_numpy",
    "full",
    "gelu",
    "int32",
    "int8",
    "is_grad_enabled",
    "log",
    "log_softmax",
    "matmul",
    "max",
    "mean",
    "mul",
    "ones",
    "relu",
    "no_grad",
    "reset_arena_counters",
    "set_grad_enabled",
    "silu",
    "softmax",
    "sub",
    "sum",
    "tanh",
    "tensor",
    "compile",
    "load",
    "save",
    "models",
    "QuantizedLinear",
    "quantize_model",
    "trace",
    "CompiledFunction",
    "zeros",
    "data",
    "nn",
    "optim",
]
