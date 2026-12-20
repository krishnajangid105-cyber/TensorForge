from __future__ import annotations

import math
from collections.abc import Iterable

import tensorforge as tf
from tensorforge import Tensor


class Optimizer:
    def __init__(self, params: Iterable[Tensor]) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")

    def zero_grad(self) -> None:
        for param in self.params:
            param.grad = None

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, params: Iterable[Tensor], lr: float, momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._buffers = [tf.zeros(list(p.shape)) for p in self.params]

    def step(self) -> None:
        for param, buf in zip(self.params, self._buffers):
            if param.grad is not None:
                tf.sgd_step(param, param.grad, buf, self.lr, self.momentum, self.weight_decay)


class AdamW(Optimizer):
    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 1e-2) -> None:
        super().__init__(params)
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._steps = 0
        self._exp_avg = [tf.zeros(list(p.shape)) for p in self.params]
        self._exp_avg_sq = [tf.zeros(list(p.shape)) for p in self.params]

    def state_dict(self) -> dict:
        return {"steps": self._steps, "exp_avg": [m.clone() for m in self._exp_avg],
                "exp_avg_sq": [v.clone() for v in self._exp_avg_sq]}

    def load_state_dict(self, state: dict) -> None:
        self._steps = state["steps"]
        for dst, src in zip(self._exp_avg, state["exp_avg"]):
            dst.copy_(src)
        for dst, src in zip(self._exp_avg_sq, state["exp_avg_sq"]):
            dst.copy_(src)

    def step(self) -> None:
        self._steps += 1
        beta1, beta2 = self.betas
        for param, m, v in zip(self.params, self._exp_avg, self._exp_avg_sq):
            if param.grad is not None:
                tf.adamw_step(param, param.grad, m, v, self.lr, beta1, beta2, self.eps, self.weight_decay, self._steps)


def clip_grad_norm_(params: Iterable[Tensor], max_norm: float) -> float:
    """Scales gradients in place so their global L2 norm is at most `max_norm`; returns the original norm."""
    grads = [p.grad for p in params if p.grad is not None]
    total = math.sqrt(sum(tf.sum(g * g).item() for g in grads))
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for g in grads:
            g.copy_(g * scale)
    return total
