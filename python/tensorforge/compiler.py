from __future__ import annotations

import functools

from ._tensorforge import Graph, Tensor, Tracer


def trace() -> Tracer:
    """Context manager that records every supported op executed inside it.

    Register example inputs with ``input()`` and results with ``output()``, then
    take ``graph()`` to optimize or run it::

        with tf.trace() as t:
            y = model(t.input(x))
            t.output(y)
        graph = t.graph()
    """
    return Tracer()


class CompiledFunction:
    """A function traced into an IR graph per input signature, optimized, and replayed.

    The graph is forward-only: it does not record autograd history, and tensors
    captured from the enclosing scope (e.g. model weights) are frozen into the
    graph as constants at trace time. Python control flow is evaluated once, at
    trace time.
    """

    def __init__(self, fn, optimize: bool = True) -> None:
        self._fn = fn
        self._optimize = optimize
        self._cache: dict[tuple, tuple[Graph, bool]] = {}
        self.graph: Graph | None = None
        self.stats: dict[str, int] = {}
        functools.update_wrapper(self, fn)

    def __call__(self, *args: Tensor):
        for arg in args:
            if not isinstance(arg, Tensor):
                raise TypeError("compiled functions accept only Tensor arguments")
        key = tuple((tuple(a.shape), a.dtype) for a in args)
        if key not in self._cache:
            self._cache[key] = self._build(args)
        graph, single = self._cache[key]
        self.graph = graph
        outputs = graph.run(list(args))
        return outputs[0] if single else tuple(outputs)

    def _build(self, args: tuple[Tensor, ...]) -> tuple[Graph, bool]:
        tracer = Tracer()
        with tracer:
            inputs = [tracer.input(a) for a in args]
            result = self._fn(*inputs)
            single = isinstance(result, Tensor)
            for out in (result,) if single else result:
                tracer.output(out)
        graph = tracer.graph()
        self.stats = graph.optimize() if self._optimize else {}
        return graph, single

    @property
    def num_graphs(self) -> int:
        return len(self._cache)


def compile(fn=None, *, optimize: bool = True):  # noqa: A001 - mirrors the public API name
    """Decorator: ``@tf.compile`` or ``@tf.compile(optimize=False)``."""
    if fn is None:
        return lambda f: CompiledFunction(f, optimize)
    return CompiledFunction(fn, optimize)
