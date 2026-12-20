from __future__ import annotations

import pickle
from pathlib import Path

from ._tensorforge import DType, Tensor, from_bytes

_TENSOR = "__tensorforge_tensor__"


def _pack(obj):
    if isinstance(obj, Tensor):
        return (_TENSOR, tuple(obj.shape), obj.dtype.name, obj.tobytes())
    if isinstance(obj, dict):
        return {key: _pack(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_pack(value) for value in obj)
    return obj


def _unpack(obj):
    if isinstance(obj, tuple) and len(obj) == 4 and obj[0] == _TENSOR:
        _, shape, dtype, payload = obj
        return from_bytes(payload, list(shape), getattr(DType, dtype))
    if isinstance(obj, dict):
        return {key: _unpack(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unpack(value) for value in obj)
    return obj


def save(obj, path: str | Path) -> None:
    """Pickles nested dicts/lists of tensors and plain Python values."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(_pack(obj), handle, protocol=pickle.HIGHEST_PROTOCOL)


def load(path: str | Path):
    with open(path, "rb") as handle:
        return _unpack(pickle.load(handle))
