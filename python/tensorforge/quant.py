from __future__ import annotations

import copy

import tensorforge as tf
from tensorforge import Tensor
from tensorforge.nn import Linear, Module


class QuantizedLinear(Module):
    """Inference-only Linear with symmetric int8 weights.

    The weight matrix is stored as int8 [out, in] with one scale per output row
    (or a single scale); activations are quantized dynamically per call and the
    matmul runs with int32 accumulation before an FP32 dequantize.
    """

    def __init__(self, weight_q: Tensor, weight_scale: Tensor, bias: Tensor | None, per_channel: bool) -> None:
        super().__init__()
        self.out_features, self.in_features = weight_q.shape
        self.weight_q = weight_q
        self.weight_scale = weight_scale
        self.bias = bias
        self.per_channel = per_channel

    @classmethod
    def from_linear(cls, linear: Linear, per_channel: bool = True) -> QuantizedLinear:
        weight_q, scale = tf.quantize(linear.weight, 0 if per_channel else None)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(weight_q, scale, bias, per_channel)

    def dequantized_weight(self) -> Tensor:
        return tf.dequantize(self.weight_q, self.weight_scale, 0 if self.per_channel else None)

    def forward(self, x: Tensor) -> Tensor:
        return tf.quantized_linear(x, self.weight_q, self.weight_scale, self.bias)


def quantize_model(model: Module, per_channel: bool = True) -> Module:
    """Returns a copy of `model` whose Linear layers are replaced by QuantizedLinear.

    Only layers registered as submodules are converted (this includes the
    projections inside MultiHeadAttention). The original model is untouched;
    submodules that contain no Linear are shared with it, not copied.
    """
    return _convert(model, per_channel)[0]


def _convert(module: Module, per_channel: bool) -> tuple[Module, bool]:
    if isinstance(module, Linear):
        return QuantizedLinear.from_linear(module, per_channel), True
    converted = {name: _convert(child, per_channel) for name, child in module._modules.items()}
    if not any(changed for _, changed in converted.values()):
        return module, False
    clone = copy.copy(module)
    object.__setattr__(clone, "_parameters", dict(module._parameters))
    object.__setattr__(clone, "_modules", {name: child for name, (child, _) in converted.items()})
    for name, (child, _) in converted.items():
        if name in clone.__dict__:
            object.__setattr__(clone, name, child)
    return clone, True
