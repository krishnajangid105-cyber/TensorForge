from __future__ import annotations

import math
from collections.abc import Iterator

import tensorforge as tf
from tensorforge import Tensor


def Parameter(data: Tensor) -> Tensor:
    """Mark a tensor as a trainable leaf; Module discovers it by this flag."""
    param = data.detach()
    param.requires_grad = True
    param._tf_parameter = True
    return param


class Module:
    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value) -> None:
        if isinstance(value, Tensor) and getattr(value, "_tf_parameter", False):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        seen: set[int] = set()
        for name, param in self._walk(prefix):
            if id(param) not in seen:
                seen.add(id(param))
                yield name, param

    def _walk(self, prefix: str) -> Iterator[tuple[str, Tensor]]:
        for name, param in self._parameters.items():
            yield prefix + name, param
        for name, module in self._modules.items():
            yield from module._walk(f"{prefix}{name}.")

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]

    def children(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def zero_grad(self) -> None:
        for param in self.parameters():
            param.grad = None

    def train(self, mode: bool = True) -> Module:
        object.__setattr__(self, "training", mode)
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Module:
        return self.train(False)

    def state_dict(self) -> dict[str, Tensor]:
        return {name: param.clone() for name, param in self.named_parameters()}

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        params = dict(self.named_parameters())
        if params.keys() != state.keys():
            raise KeyError(f"state keys differ: missing={sorted(params.keys() - state.keys())} "
                           f"unexpected={sorted(state.keys() - params.keys())}")
        for name, param in params.items():
            if tuple(param.shape) != tuple(state[name].shape):
                raise ValueError(f"shape mismatch for {name}: {tuple(param.shape)} vs {tuple(state[name].shape)}")
            param.copy_(state[name])

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class Sequential(Module):
    def __init__(self, *modules: Module) -> None:
        super().__init__()
        for index, module in enumerate(modules):
            self._modules[str(index)] = module

    def forward(self, x: Tensor) -> Tensor:
        for module in self._modules.values():
            x = module(x)
        return x

    def __getitem__(self, index: int) -> Module:
        return list(self._modules.values())[index]

    def __len__(self) -> int:
        return len(self._modules)


class ModuleList(Module):
    def __init__(self, modules=()) -> None:
        super().__init__()
        for module in modules:
            self.append(module)

    def append(self, module: Module) -> None:
        self._modules[str(len(self._modules))] = module

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def __getitem__(self, index: int) -> Module:
        return list(self._modules.values())[index]

    def __len__(self) -> int:
        return len(self._modules)


def _uniform(shape: list[int], bound: float) -> Tensor:
    return (tf.rand(shape) * 2.0 - 1.0) * bound


class Linear(Module):
    """y = x @ weight.T + bias with weight shaped [out_features, in_features]."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        bound = 1.0 / math.sqrt(in_features)
        self.weight = Parameter(_uniform([out_features, in_features], bound))
        self.bias = Parameter(_uniform([out_features], bound)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        lead = list(x.shape[:-1])
        y = x.reshape([-1, self.in_features]) @ self.weight.T
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(lead + [self.out_features])


class Conv2D(Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride: int = 1, padding: int = 0,
                 bias: bool = True) -> None:
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
        self.stride = stride
        self.padding = padding
        bound = 1.0 / math.sqrt(in_channels * kh * kw)
        self.weight = Parameter(_uniform([out_channels, in_channels, kh, kw], bound))
        self.bias = Parameter(_uniform([out_channels], bound)) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = tf.conv2d(x, self.weight, self.stride, self.padding)
        if self.bias is not None:
            y = y + self.bias.reshape([1, -1, 1, 1])
        return y


class MaxPool2D(Module):
    def __init__(self, kernel_size: int, stride: int | None = None) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride or kernel_size

    def forward(self, x: Tensor) -> Tensor:
        return tf.max_pool2d(x, self.kernel_size, self.stride)


class Embedding(Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, std: float = 1.0) -> None:
        super().__init__()
        self.weight = Parameter(tf.randn([num_embeddings, embedding_dim]) * std)

    def forward(self, indices: Tensor) -> Tensor:
        return tf.embedding(self.weight, indices)


class LayerNorm(Module):
    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = Parameter(tf.ones([normalized_shape]))
        self.bias = Parameter(tf.zeros([normalized_shape]))

    def forward(self, x: Tensor) -> Tensor:
        return tf.layer_norm(x, self.weight, self.bias, self.eps)


class MultiHeadAttention(Module):
    """Self-attention over [batch, time, embed] with an optional causal mask."""

    def __init__(self, embed_dim: int, num_heads: int, causal: bool = True) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.causal = causal
        self.qkv = Linear(embed_dim, 3 * embed_dim)
        self.proj = Linear(embed_dim, embed_dim)
        self._masks: dict[int, Tensor] = {}

    def forward(self, x: Tensor) -> Tensor:
        batch, time, embed = x.shape
        heads, head_dim = self.num_heads, embed // self.num_heads
        qkv = self.qkv(x).reshape([batch, time, 3, heads, head_dim]).permute([2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(head_dim))
        if self.causal:
            if time not in self._masks:
                self._masks[time] = tf.causal_mask(time)
            scores = scores + self._masks[time]
        context = tf.softmax(scores, -1) @ v
        return self.proj(context.permute([0, 2, 1, 3]).reshape([batch, time, embed]))


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return tf.relu(x)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return tf.gelu(x)


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return tf.silu(x)


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return tf.tanh(x)


class Flatten(Module):
    """Flattens everything after the batch dimension."""

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape([x.shape[0], -1])


class CrossEntropyLoss(Module):
    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        classes = logits.shape[-1]
        return tf.cross_entropy(logits.reshape([-1, classes]), targets.reshape([-1]))
