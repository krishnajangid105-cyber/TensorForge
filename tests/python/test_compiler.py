import numpy as np
import pytest

import tensorforge as tf
from tensorforge import nn

ATOL = 1e-5
RNG = np.random.default_rng(21)


def randn(*shape):
    return tf.tensor(RNG.standard_normal(shape).astype(np.float32))


def allocations(fn):
    tf.reset_arena_counters()
    result = fn()
    return tf.arena_stats()["allocations"], result


def close(actual, expected):
    np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=ATOL, rtol=1e-5)


def make_mlp(sizes, act=nn.ReLU):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


def test_mlp_matches_eager_and_fuses_every_layer():
    tf.manual_seed(1)
    model = make_mlp([32, 64, 64, 10])
    x = randn(8, 32)
    with tf.no_grad():
        expected = model(x)
    compiled = tf.compile(lambda t: model(t))
    close(compiled(x), expected)
    counts = compiled.graph.op_counts()
    assert counts["fused_matmul"] == 3
    for gone in ("matmul", "add", "relu", "permute", "reshape"):
        assert gone not in counts, counts
    assert compiled.stats["fused_matmul"] == 3 and compiled.stats["folded"] == 3


@pytest.mark.parametrize("act_cls", [nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh])
@pytest.mark.parametrize("k", [7, 64, 300])
def test_epilogue_activations_and_multi_block_k(act_cls, k):
    tf.manual_seed(2)
    model = make_mlp([k, 37, 5], act_cls)  # odd sizes exercise edge tiles; k=300 spans two K blocks
    x = randn(13, k)
    with tf.no_grad():
        expected = model(x)
    compiled = tf.compile(lambda t: model(t))
    close(compiled(x), expected)
    assert compiled.graph.op_counts()["fused_matmul"] == 2


def test_fused_matmul_reduces_intermediate_allocations():
    tf.manual_seed(3)
    model = make_mlp([64, 128, 128, 16])
    x = randn(32, 64)

    def eager():
        with tf.no_grad():
            return model(x)

    compiled = tf.compile(lambda t: model(t))
    compiled(x)  # trace outside the measured region
    eager_allocs, expected = allocations(eager)
    fused_allocs, got = allocations(lambda: compiled(x))
    close(got, expected)
    assert fused_allocs == 3, "one output tensor per fused matmul"
    # eager: matmul + bias-add + relu per hidden layer (3 + 3) and matmul + bias-add for the output layer
    assert eager_allocs == 8, eager_allocs


def test_elementwise_chain_is_a_single_pass():
    def f(a, b):
        return tf.relu(a * b + a) * 2.0 - b

    a, b = randn(64, 100), randn(64, 100)
    expected = f(a, b)
    compiled = tf.compile(f)
    close(compiled(a, b), expected)
    assert compiled.graph.op_counts() == {"input": 2, "constant": 1, "fused_elementwise": 1}
    assert compiled.stats["fused_elementwise"] == 1 and compiled.stats["elementwise_absorbed"] == 4

    eager_allocs, _ = allocations(lambda: f(a, b))
    fused_allocs, _ = allocations(lambda: compiled(a, b))
    assert fused_allocs == 1
    assert eager_allocs == 6  # five op outputs plus the materialized scalar 2.0


@pytest.mark.parametrize(
    "sa,sb",
    [((3, 4), (3, 4)), ((3, 1), (1, 4)), ((5, 7), (7,)), ((2, 3, 600), (600,)), ((1,), (9, 1)), ((1000,), (1000,))],
)
def test_fused_elementwise_handles_broadcasting(sa, sb):
    def f(a, b):
        return tf.exp(tf.tanh(a) - b * 0.5) / (tf.gelu(b) * tf.silu(a) + 3.0)

    a, b = randn(*sa), randn(*sb)
    expected = f(a, b)
    compiled = tf.compile(f)
    close(compiled(a, b), expected)
    assert compiled.graph.op_counts().get("fused_elementwise", 0) >= 1


def test_fused_elementwise_on_strided_inputs():
    def f(a, b):
        return tf.relu(a - b) * a + b

    base_a, base_b = randn(40, 30), randn(30, 40)
    a, b = base_a.T, base_b[:, ::-1]  # transposed and negatively strided views
    expected = f(a, b)
    close(tf.compile(f)(a, b), expected)


def test_chain_split_when_inputs_exceed_fusion_limit():
    def f(a, b, c, d, e, g):
        return ((a + b) * (c - d) + (e * g)) / (a + 2.0)

    args = [randn(6, 5) for _ in range(6)]
    expected = f(*args)
    compiled = tf.compile(f)
    close(compiled(*args), expected)
    counts = compiled.graph.op_counts()
    assert counts.get("fused_elementwise", 0) >= 2


def test_multi_use_values_are_not_duplicated_or_lost():
    def f(a):
        e = tf.exp(a)
        return e + 1.0, e * 2.0  # e feeds two consumers and must be computed once

    a = randn(4, 4)
    e1, e2 = f(a)
    compiled = tf.compile(f)
    o1, o2 = compiled(a)
    close(o1, e1)
    close(o2, e2)
    assert compiled.graph.op_counts()["exp"] == 1


def test_shared_operand_inside_a_chain():
    def f(a):
        x = tf.tanh(a)
        return x * x + x

    a = randn(5, 9)
    compiled = tf.compile(f)
    close(compiled(a), f(a))
    assert compiled.graph.op_counts().get("fused_elementwise") == 1


def test_matmul_with_reused_output_stays_unfused_but_correct():
    w, bias = randn(6, 4), randn(4)

    def f(a):
        h = a @ w
        return tf.relu(h + bias) + h

    a = randn(5, 6)
    compiled = tf.compile(f)
    close(compiled(a), f(a))
    assert "fused_matmul" not in compiled.graph.op_counts()


def test_non_row_bias_is_not_fused_into_epilogue():
    w = randn(6, 4)
    col_bias = randn(5, 1)

    def f(a):
        return tf.relu(a @ w + col_bias)

    a = randn(5, 6)
    compiled = tf.compile(f)
    close(compiled(a), f(a))
    counts = compiled.graph.op_counts()
    assert "fused_matmul" not in counts and counts["matmul"] == 1  # a per-row bias cannot use the column epilogue
    assert counts["fused_elementwise"] == 1  # but add + relu still collapse into one pass


def test_matmul_without_bias_fuses_activation_only():
    w = randn(8, 8)
    compiled = tf.compile(lambda a: tf.gelu(a @ w))
    a = randn(3, 8)
    close(compiled(a), tf.gelu(a @ w))
    assert compiled.graph.op_counts() == {"input": 1, "constant": 1, "fused_matmul": 1}


def test_constant_folding_and_dead_code_elimination():
    w = randn(5, 3)

    def f(a):
        _unused = tf.exp(a) * 3.0  # traced but never used
        folded = tf.exp(w.T) * 0.5  # depends only on constants
        return a @ folded

    a = randn(4, 3)
    expected = f(a)
    compiled = tf.compile(f)
    close(compiled(a), expected)
    counts = compiled.graph.op_counts()
    assert "exp" not in counts and counts.get("matmul", 0) + counts.get("fused_matmul", 0) == 1
    assert compiled.stats["folded"] >= 3 and compiled.stats["removed"] >= 2


def test_reduction_softmax_and_shape_ops():
    def f(x):
        p = tf.softmax(x.reshape([4, 6]), -1)
        s = tf.sum(p * x.reshape([4, 6]), dim=1, keepdim=True)
        return tf.max(tf.log_softmax(x.reshape([4, 6]), 1) - s, dim=0), tf.mean(x.T.reshape([6, 4]))

    x = randn(2, 12)
    e1, e2 = f(x)
    c1, c2 = tf.compile(f)(x)
    close(c1, e1)
    close(c2, e2)


def test_3d_mlp_reshapes_collapse():
    tf.manual_seed(5)
    model = make_mlp([16, 32, 8])
    x = randn(3, 5, 16)
    with tf.no_grad():
        expected = model(x)
    compiled = tf.compile(lambda t: model(t))
    close(compiled(x), expected)
    assert tuple(compiled(x).shape) == (3, 5, 8)
    assert compiled.graph.op_counts()["fused_matmul"] == 2


def test_cache_is_keyed_by_input_signature():
    compiled = tf.compile(lambda a: tf.relu(a) + 1.0)
    compiled(randn(3, 3))
    compiled(randn(3, 3))
    assert compiled.num_graphs == 1
    out = compiled(randn(2, 5))
    assert tuple(out.shape) == (2, 5) and compiled.num_graphs == 2


def test_decorator_forms_and_optimize_flag():
    @tf.compile
    def plain(a):
        return tf.exp(a) + 1.0

    @tf.compile(optimize=False)
    def raw(a):
        return tf.exp(a) + 1.0

    a = randn(7)
    close(plain(a), tf.exp(a) + 1.0)
    close(raw(a), tf.exp(a) + 1.0)
    assert "fused_elementwise" in plain.graph.op_counts()
    assert "fused_elementwise" not in raw.graph.op_counts() and raw.stats == {}


def test_trace_context_api():
    w = randn(4, 4)
    x = randn(3, 4)
    with tf.trace() as t:
        y = tf.relu(t.input(x) @ w)
        t.output(y)
    graph = t.graph()
    stats = graph.optimize()
    assert stats["fused_matmul"] == 1
    (out,) = graph.run([x])
    close(out, tf.relu(x @ w))
    assert "fused_matmul" in graph.dump()


def test_unsupported_ops_fail_loudly_and_restore_state():
    compiled = tf.compile(lambda a: a[0] + 1.0)
    with pytest.raises(RuntimeError, match="not supported by the compiler"):
        compiled(randn(3, 3))
    assert tf.is_grad_enabled()
    x = tf.tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    assert (x * 2.0).requires_grad  # tracing hook and no-grad mode were cleaned up


def test_graph_validates_inputs_and_rejects_non_tensors():
    compiled = tf.compile(lambda a: a + 1.0)
    compiled(randn(2, 2))
    with pytest.raises(ValueError):
        compiled.graph.run([randn(3, 3)])
    with pytest.raises(ValueError):
        compiled.graph.run([])
    with pytest.raises(TypeError):
        compiled(3.0)


def test_compiled_graph_is_inference_only():
    w = tf.tensor(np.ones((2, 2), dtype=np.float32), requires_grad=True)
    compiled = tf.compile(lambda a: a @ w)
    out = compiled(randn(2, 2))
    assert not out.requires_grad


def test_intermediates_are_freed_after_last_use():
    tf.manual_seed(6)
    model = make_mlp([256, 256, 256, 256, 8])
    x = randn(64, 256)
    compiled = tf.compile(lambda t: model(t))
    compiled(x)
    before = tf.arena_stats()["bytes_in_use"]
    out = compiled(x)
    held = tf.arena_stats()["bytes_in_use"] - before
    assert held <= 64 * 1024, held  # only the output survives; no layer activations are retained
