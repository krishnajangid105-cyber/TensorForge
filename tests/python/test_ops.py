import math

import numpy as np
import pytest

import tensorforge as tf

ATOL = 1e-5
RNG = np.random.default_rng(0)


def rand(*shape, low=-1.0, high=1.0):
    return RNG.uniform(low, high, size=shape).astype(np.float32)


def close(actual, expected, atol=ATOL, rtol=1e-5):
    np.testing.assert_allclose(actual.numpy(), expected, atol=atol, rtol=rtol)


erf = np.vectorize(math.erf, otypes=[np.float32])

BINARY = {
    "add": (tf.add, np.add),
    "sub": (tf.sub, np.subtract),
    "mul": (tf.mul, np.multiply),
    "div": (tf.div, np.divide),
}

SHAPE_PAIRS = [
    ((3, 4), (3, 4)),
    ((3, 4), (4,)),
    ((3, 1), (1, 4)),
    ((2, 1, 5), (3, 1)),
    ((), (2, 3)),
    ((1,), (7,)),
    ((5, 1, 6, 1), (7, 1, 5)),
    ((0, 3), (1, 3)),
    ((130, 77), (77,)),
    ((130, 1), (1, 77)),
]


@pytest.mark.parametrize("name", BINARY)
@pytest.mark.parametrize("sa,sb", SHAPE_PAIRS)
def test_binary_broadcast(name, sa, sb):
    fn, ref = BINARY[name]
    a, b = rand(*sa), rand(*sb, low=0.5, high=2.0)
    close(fn(tf.tensor(a), tf.tensor(b)), ref(a, b))


@pytest.mark.parametrize("name", BINARY)
def test_binary_on_strided_inputs(name):
    fn, ref = BINARY[name]
    a = rand(6, 9, 5)
    b = rand(5, 9, 6, low=0.5, high=2.0)
    ta = tf.tensor(a).transpose(0, 2)
    tb = tf.tensor(b)[:, ::-1, :1]
    close(fn(ta, tb), ref(a.transpose(2, 1, 0), b[:, ::-1, :1]))
    close(fn(tf.tensor(a)[::2, 1:7], tf.tensor(a)[1::2, 2:8][:3]), ref(a[::2, 1:7], a[1::2, 2:8][:3]))


def test_large_tensor_exercises_chunked_path():
    a, b = rand(300_000), rand(300_000)
    close(tf.mul(tf.tensor(a), tf.tensor(b)), a * b)
    a2, b2 = rand(600, 500), rand(500)
    close(tf.add(tf.tensor(a2), tf.tensor(b2)), a2 + b2)


def test_scalar_operators():
    a = rand(4, 3)
    t = tf.tensor(a)
    close(t + 2, a + 2)
    close(2 + t, 2 + a)
    close(t - 1.5, a - 1.5)
    close(1.5 - t, 1.5 - a)
    close(t * 3, a * 3)
    close(3 * t, 3 * a)
    close(t / 4, a / 4)
    close(4 / (t + 3), 4 / (a + 3))
    close(-t, -a)
    close(t + t, a + a)
    with pytest.raises(TypeError):
        t + "x"


def test_broadcast_failure():
    with pytest.raises(ValueError):
        tf.add(tf.zeros([3, 2]), tf.zeros([3, 3]))


def test_non_float_inputs_rejected():
    with pytest.raises(ValueError):
        tf.add(tf.zeros([2], dtype=tf.int32), tf.zeros([2]))


UNARY = {
    "exp": (tf.exp, np.exp, (-3, 3)),
    "log": (tf.log, np.log, (0.1, 5)),
    "tanh": (tf.tanh, np.tanh, (-4, 4)),
    "relu": (tf.relu, lambda x: np.maximum(x, 0), (-2, 2)),
    "silu": (tf.silu, lambda x: x / (1 + np.exp(-x)), (-6, 6)),
    "gelu": (tf.gelu, lambda x: 0.5 * x * (1 + erf(x / np.sqrt(2))), (-4, 4)),
}


@pytest.mark.parametrize("name", UNARY)
@pytest.mark.parametrize("shape", [(17,), (5, 7), (3, 1, 9), (), (0, 4), (200, 300)])
def test_unary_ops(name, shape):
    fn, ref, (lo, hi) = UNARY[name]
    x = rand(*shape, low=lo, high=hi)
    close(fn(tf.tensor(x)), ref(x))


@pytest.mark.parametrize("name", UNARY)
def test_unary_on_strided_input(name):
    fn, ref, (lo, hi) = UNARY[name]
    x = rand(8, 10, low=lo, high=hi)
    t = tf.tensor(x)
    close(fn(t.T), ref(x.T))
    close(fn(t[::2, ::-3]), ref(x[::2, ::-3]))


def test_method_forms_match_functions():
    x = rand(3, 4, low=0.2, high=2)
    t = tf.tensor(x)
    close(t.exp(), np.exp(x))
    close(t.relu(), np.maximum(x, 0))
    close(t.sum(), x.sum())
    close(t.matmul(t.T), x @ x.T)
    close(t @ t.T, x @ x.T)


REDUCE = {
    "sum": (tf.sum, np.sum),
    "mean": (tf.mean, np.mean),
    "max": (tf.max, np.max),
}

DIMS = [None, 0, 1, 2, -1, (0, 2), (1, 2), (0, 1, 2), [-1, 0]]


@pytest.mark.parametrize("name", REDUCE)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("keepdim", [False, True])
def test_reductions(name, dim, keepdim):
    fn, ref = REDUCE[name]
    x = rand(6, 7, 8)
    axis = tuple(dim) if isinstance(dim, list) else dim
    expected = ref(x, axis=axis, keepdims=keepdim)
    actual = fn(tf.tensor(x), dim=dim, keepdim=keepdim)
    assert tuple(actual.shape) == np.shape(expected)
    close(actual, expected)


@pytest.mark.parametrize("name", REDUCE)
def test_reductions_on_strided_input(name):
    fn, ref = REDUCE[name]
    x = rand(9, 10, 11)
    t = tf.tensor(x).permute([2, 0, 1])[::2, 1:, ::-2]
    expected = ref(x.transpose(2, 0, 1)[::2, 1:, ::-2], axis=(0, 2))
    close(fn(t, dim=(0, 2)), expected)
    close(fn(t), ref(x.transpose(2, 0, 1)[::2, 1:, ::-2]))


def test_reduction_edge_cases():
    assert tf.sum(tf.zeros([0, 3])).item() == 0.0
    assert tf.sum(tf.zeros([0, 3]), dim=0).numpy().tolist() == [0.0, 0.0, 0.0]
    assert tf.sum(tf.tensor(2.5)).item() == 2.5
    with pytest.raises(ValueError):
        tf.max(tf.zeros([0, 3]))
    with pytest.raises(IndexError):
        tf.sum(tf.zeros([2, 2]), dim=2)
    with pytest.raises(ValueError):
        tf.sum(tf.zeros([2, 2]), dim=(0, 0))
    big = rand(2000, 150)
    close(tf.sum(tf.tensor(big), dim=0), big.sum(axis=0), atol=1e-3)
    close(tf.mean(tf.tensor(big)), big.mean(), atol=1e-5)


GEMM_SHAPES = [(1, 1, 1), (1, 7, 3), (7, 1, 5), (5, 3, 1), (13, 17, 19), (64, 64, 64), (65, 63, 67),
               (100, 33, 129), (6, 16, 256), (7, 17, 257), (97, 513, 300), (130, 70, 520)]


@pytest.mark.parametrize("backend", list(tf.GemmBackend.__members__.values()))
@pytest.mark.parametrize("m,n,k", GEMM_SHAPES)
def test_gemm_matches_numpy(backend, m, n, k):
    a, b = rand(m, k), rand(k, n)
    close(tf.matmul(tf.tensor(a), tf.tensor(b), backend), a @ b, atol=ATOL, rtol=1e-4)


@pytest.mark.parametrize("backend", list(tf.GemmBackend.__members__.values()))
def test_gemm_strided_operands(backend):
    a, b = rand(40, 30), rand(50, 40)
    close(tf.matmul(tf.tensor(a).T, tf.tensor(b).T, backend), a.T @ b.T, rtol=1e-4)
    c, d = rand(40, 30), rand(25, 50)
    close(tf.matmul(tf.tensor(c)[:, 3:20], tf.tensor(d)[3:20, ::2], backend), c[:, 3:20] @ d[3:20, ::2], rtol=1e-4)


@pytest.mark.parametrize("backend", list(tf.GemmBackend.__members__.values()))
def test_batched_matmul_broadcasts(backend):
    a, b = rand(4, 1, 9, 5), rand(3, 5, 11)
    close(tf.matmul(tf.tensor(a), tf.tensor(b), backend), a @ b, rtol=1e-4)
    d, e = rand(2, 3), rand(3, 4)
    close(tf.matmul(tf.tensor(d), tf.tensor(e), backend), d @ e, rtol=1e-4)
    c = rand(8, 6, 6)
    close(tf.matmul(tf.tensor(c).transpose(1, 2), tf.tensor(c), backend), c.transpose(0, 2, 1) @ c, rtol=1e-4)


def test_matmul_errors():
    with pytest.raises(ValueError):
        tf.matmul(tf.zeros([2, 3]), tf.zeros([4, 2]))
    with pytest.raises(ValueError):
        tf.matmul(tf.zeros([3]), tf.zeros([3, 2]))
    assert tf.matmul(tf.zeros([3, 0]), tf.ones([0, 2])).numpy().tolist() == [[0, 0]] * 3
    assert tf.matmul(tf.zeros([0, 3]), tf.ones([3, 2])).shape == (0, 2)


@pytest.mark.parametrize("m", [1, 2, 4, 7, 8, 9, 16])
@pytest.mark.parametrize("n,k", [(1, 1), (5, 3), (130, 70), (600, 33), (1030, 257)])
@pytest.mark.parametrize("layout", ["plain", "b_transposed", "a_and_b_transposed", "sliced"])
def test_skinny_gemm_paths_match_numpy(m, n, k, layout):
    a, b = rand(m, k), rand(k, n)
    ta, tb = tf.tensor(a), tf.tensor(b)
    if layout == "b_transposed":
        tb = tf.tensor(np.ascontiguousarray(b.T)).T
    elif layout == "a_and_b_transposed":
        ta, tb = tf.tensor(np.ascontiguousarray(a.T)).T, tf.tensor(np.ascontiguousarray(b.T)).T
    elif layout == "sliced":
        ta = tf.tensor(np.concatenate([a, rand(m, 3)], 1))[:, :k]
        tb = tf.tensor(np.concatenate([b, rand(k, 4)], 1))[:, :n]
    close(tf.matmul(ta, tb), a @ b, atol=ATOL, rtol=1e-4)
