from __future__ import annotations

import array
import gzip
import os
import struct
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import tensorforge as tf
from tensorforge import Tensor


class Dataset:
    def __len__(self) -> int:
        raise NotImplementedError

    def batch(self, indices: Tensor | slice) -> tuple[Tensor, ...]:
        """Returns the samples selected by an int32 index tensor or a slice."""
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *tensors: Tensor) -> None:
        if not tensors or any(t.shape[0] != tensors[0].shape[0] for t in tensors):
            raise ValueError("tensors must share their first dimension")
        self.tensors = tensors

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def batch(self, indices: Tensor | slice) -> tuple[Tensor, ...]:
        if isinstance(indices, slice):
            return tuple(t[indices] for t in self.tensors)
        return tuple(tf.index_select(t, indices) for t in self.tensors)


class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int = 1, shuffle: bool = False, drop_last: bool = False) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

    def __len__(self) -> int:
        full, rest = divmod(len(self.dataset), self.batch_size)
        return full + (0 if self.drop_last or rest == 0 else 1)

    def __iter__(self) -> Iterator[tuple[Tensor, ...]]:
        n = len(self.dataset)
        order = tf.randperm(n) if self.shuffle else None
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            if self.drop_last and stop - start < self.batch_size:
                return
            yield self.dataset.batch(order[start:stop] if order is not None else slice(start, stop))


_MNIST_MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/",
    "http://yann.lecun.com/exdb/mnist/",
)


def _fetch(name: str, root: Path) -> bytes:
    path = root / name
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        errors = []
        for mirror in _MNIST_MIRRORS:
            try:
                with urllib.request.urlopen(mirror + name, timeout=30) as response:
                    payload = response.read()
                gzip.decompress(payload)
                path.write_bytes(payload)
                break
            except Exception as exc:  # noqa: BLE001 - any failure moves on to the next mirror
                errors.append(f"{mirror}: {exc}")
        else:
            raise RuntimeError("could not download MNIST:\n" + "\n".join(errors))
    return gzip.decompress(path.read_bytes())


def load_mnist(root: str | os.PathLike = "data/mnist", train: bool = True) -> TensorDataset:
    """Downloads (once) and parses MNIST into float32 [N, 1, 28, 28] in [0, 1] and int32 labels."""
    prefix = "train" if train else "t10k"
    images = _fetch(f"{prefix}-images-idx3-ubyte.gz", Path(root))
    labels = _fetch(f"{prefix}-labels-idx1-ubyte.gz", Path(root))
    _, count, rows, cols = struct.unpack(">IIII", images[:16])
    _, label_count = struct.unpack(">II", labels[:8])
    if count != label_count:
        raise ValueError("MNIST image and label counts differ")
    x = tf.from_u8(memoryview(images)[16:], [count, 1, rows, cols], tf.float32, 1.0 / 255.0)
    y = tf.from_u8(memoryview(labels)[8:], [count], tf.int32)
    return TensorDataset(x, y)


def synthetic_mnist(train_size: int = 2048, test_size: int = 512, classes: int = 10, size: int = 28,
                    noise: float = 0.6) -> tuple[TensorDataset, TensorDataset]:
    """Class-prototype images plus Gaussian noise: MNIST-shaped, learnable, and offline."""
    prototypes = tf.randn([classes, 1, size, size])

    def make(count: int) -> TensorDataset:
        labels = tf.randint(0, classes, [count])
        return TensorDataset(tf.index_select(prototypes, labels) + tf.randn([count, 1, size, size]) * noise, labels)

    return make(train_size), make(test_size)


class CharTokenizer:
    """Maps each distinct character of a corpus (at most 256) to an int32 id."""

    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        if len(self.chars) > 256:
            raise ValueError("CharTokenizer supports at most 256 distinct characters")
        self._stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> Tensor:
        return tf.from_u8(bytes(self._stoi[c] for c in text), [len(text)], tf.int32)

    def decode(self, ids: Tensor) -> str:
        values = array.array("i")
        values.frombytes(ids.contiguous().tobytes())
        return "".join(self.chars[i] for i in values)
