import gc

import numpy as np
import pytest

import tensorforge as tf

EPS = 1e-4
ATOL = 1e-3
RNG = np.random.default_rng(1234)


def uniform(*shape, low=-1.0, high=1.0):
    return np.asarray(RNG.uniform(low, high, size=shape), dtype=np.float32)


def away_from_zero(*shape):
    mag = RNG.uniform(0.2, 1.0, size=shape)
    return np.asarray(mag * RNG.choice([-1.0, 1.0], size=shape), dtype=np.float32)


def weighted_loss(fn, arrays, weights):
    """Loss reduced in float64 so only the op under test contributes rounding noise."""
    with tf.no_grad():
        out = fn(*[tf.tensor(a) for a in arrays]).numpy().astype(np.float64)
    return float((out * weights.astype(np.float64)).sum())


def gradcheck(fn, arrays, check=None):
    """Central finite differences (eps=1e-4) against reverse-mode gradients."""
    check = range(len(arrays)) if check is None else check
    inputs = [tf.tensor(a, requires_grad=i in check) for i, a in enumerate(arrays)]
    out = fn(*inputs)
    weights = (RNG.standard_normal(out.shape) / np.sqrt(max(out.numel(), 1))).astype(np.float32)
    (out * tf.tensor(weights)).sum().backward()

    # A float32 forward pass evaluated at +-EPS cannot resolve the difference
    # better than about two ulps of the output divided by the step.
    noise = 2 * float(np.spacing(np.float32(np.abs(out.numpy()).max(initial=1e-30)))) * float(np.abs(weights).max())
    noise /= 2 * EPS

    for i in check:
        analytic = inputs[i].grad.numpy()
        numeric = np.zeros(arrays[i].shape, dtype=np.float64)
        for k in range(arrays[i].size):
            plus, minus = arrays[i].copy(), arrays[i].copy()
            plus.flat[k] += EPS
            minus.flat[k] -= EPS
            step = float(plus.flat[k]) - float(minus.flat[k])
            lp = weighted_loss(fn, [plus if j == i else a for j, a in enumerate(arrays)], weights)
            lm = weighted_loss(fn, [minus if j == i else a for j, a in enumerate(arrays)], weights)
            numeric.flat[k] = (lp - lm) / step
        np.testing.assert_allclose(analytic, numeric, atol=ATOL + noise, rtol=ATOL)


BROADCAST_PAIRS = [((3, 4), (3, 4)), ((3, 4), (4,)), ((3, 1), (1, 4)), ((2, 1, 3), (4, 1)), ((), (2, 3)), ((2, 3), ())]


@pytest.mark.parametrize("sa,sb", BROADCAST_PAIRS)
@pytest.mark.parametrize("op", [tf.add, tf.sub, tf.mul, tf.div])
def test_binary_ops(op, sa, sb):
    gradcheck(op, [uniform(*sa), away_from_zero(*sb)])


def test_operators_and_scalars():
    gradcheck(lambda a, b: (a + 2.0) * b - a / 3.0 + 1.5 - (-b), [uniform(3, 4), uniform(4)])
    gradcheck(lambda a: 2.0 / (a * a + 1.0), [uniform(5)])


@pytest.mark.parametrize(
    "name,fn,gen",
    [
        ("exp", tf.exp, lambda: uniform(3, 5, low=-2, high=2)),
        ("log", tf.log, lambda: uniform(3, 5, low=0.5, high=3)),
        ("tanh", tf.tanh, lambda: uniform(3, 5, low=-2, high=2)),
        ("relu", tf.relu, lambda: away_from_zero(3, 5)),
        ("silu", tf.silu, lambda: uniform(3, 5, low=-3, high=3)),
        ("gelu", tf.gelu, lambda: uniform(3, 5, low=-3, high=3)),
    ],
)
def test_unary_ops(name, fn, gen):
    gradcheck(fn, [gen()])


@pytest.mark.parametrize("dim", [None, 0, 1, -1, (0, 2), (1, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("reducer", [tf.sum, tf.mean, tf.max])
def test_reductions(reducer, dim, keepdim):
    # A shuffled grid with a 0.01 gap: random draws occasionally put two maxima within
    # eps of each other, and the finite difference then straddles the switch.
    x = ((RNG.permutation(60) - 30) * 0.01).astype(np.float32).reshape(3, 4, 5)
    gradcheck(lambda t: reducer(t, dim=dim, keepdim=keepdim), [x])


def test_max_splits_gradient_among_ties():
    x = tf.tensor(np.array([[1.0, 3.0, 3.0], [2.0, 0.0, 1.0]], dtype=np.float32), requires_grad=True)
    tf.max(x, dim=1).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [[0, 0.5, 0.5], [1, 0, 0]])


@pytest.mark.parametrize(
    "sa,sb",
    [((3, 4), (4, 5)), ((1, 4), (4, 1)), ((2, 3, 4), (4, 5)), ((2, 1, 3, 4), (3, 4, 2)), ((5, 3, 4), (5, 4, 2))],
)
def test_matmul(sa, sb):
    gradcheck(tf.matmul, [uniform(*sa), uniform(*sb)])


def test_matmul_only_needed_grads_are_computed():
    a = tf.tensor(uniform(3, 4), requires_grad=True)
    b = tf.tensor(uniform(4, 2))
    (a @ b).sum().backward()
    assert a.grad is not None and b.grad is None


def test_shape_ops():
    c_perm, c_resh, c_flat = (tf.tensor(uniform(*sh)) for sh in [(4, 2, 3), (4, 6), (24,)])
    c_t, c_unsq, c_sq = (tf.tensor(uniform(*sh)) for sh in [(3, 2), (2, 3, 4), (2, 4)])
    c_bc1, c_bc2 = tf.tensor(uniform(3, 2, 4)), tf.tensor(uniform(2, 5, 4))
    gradcheck(lambda t: t.transpose(0, 2) * 2.0, [uniform(2, 3, 4)])
    gradcheck(lambda t: t.permute([2, 0, 1]) * c_perm, [uniform(2, 3, 4)])
    gradcheck(lambda t: t.reshape([4, 6]) * c_resh, [uniform(2, 3, 4)])
    gradcheck(lambda t: t.view([-1]) * c_flat, [uniform(2, 3, 4)])
    gradcheck(lambda t: t.T * c_t, [uniform(2, 3)])
    gradcheck(lambda t: t.unsqueeze(1) * c_unsq, [uniform(2, 4)])
    gradcheck(lambda t: t.squeeze(1) * c_sq, [uniform(2, 1, 4)])
    gradcheck(lambda t: t.broadcast_to([3, 2, 4]) * c_bc1, [uniform(2, 4)])
    gradcheck(lambda t: t.broadcast_to([2, 5, 4]) * c_bc2, [uniform(2, 1, 4)])
    gradcheck(lambda t: t.contiguous().clone() * 3.0, [uniform(3, 4)])


@pytest.mark.parametrize(
    "key",
    [np.s_[1], np.s_[:, 2], np.s_[::2], np.s_[::-1], np.s_[1:3, ::-2], np.s_[..., 0], np.s_[None, 1:], np.s_[-1, ..., 1:3]],
)
def test_indexing(key):
    gradcheck(lambda t: t[key] * 2.0, [uniform(4, 5, 3)])


def test_indexing_scatters_into_zeros():
    x = tf.tensor(np.ones((3, 4), dtype=np.float32), requires_grad=True)
    x[1:, ::2].sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [[0, 0, 0, 0], [1, 0, 1, 0], [1, 0, 1, 0]])


@pytest.mark.parametrize("shape,dim", [((3, 5), -1), ((3, 5), 0), ((2, 3, 4), 1)])
def test_softmax_family(shape, dim):
    gradcheck(lambda t: tf.softmax(t, dim), [uniform(*shape, low=-2, high=2)])
    gradcheck(lambda t: tf.log_softmax(t, dim), [uniform(*shape, low=-2, high=2)])


def test_softmax_is_normalised_and_stable():
    x = tf.tensor(np.array([[1000.0, 1001.0, 999.0]], dtype=np.float32))
    p = tf.softmax(x, -1).numpy()
    assert np.isfinite(p).all() and abs(p.sum() - 1.0) < 1e-6


def test_cross_entropy_gradcheck_and_value():
    logits = uniform(6, 5, low=-2, high=2)
    targets = tf.tensor(RNG.integers(0, 5, size=6), dtype=tf.int32)
    gradcheck(lambda t: tf.cross_entropy(t, targets), [logits])
    shifted = logits - logits.max(axis=1, keepdims=True)
    expected = (np.log(np.exp(shifted).sum(1)) - shifted[np.arange(6), targets.numpy()]).mean()
    np.testing.assert_allclose(tf.cross_entropy(tf.tensor(logits), targets).item(), expected, atol=1e-5)


def test_cross_entropy_is_stable_for_huge_logits():
    logits = tf.tensor(np.array([[1e4, 0.0], [0.0, -1e4]], dtype=np.float32), requires_grad=True)
    loss = tf.cross_entropy(logits, tf.tensor([0, 0], dtype=tf.int32))
    loss.backward()
    assert np.isfinite(loss.item()) and np.isfinite(logits.grad.numpy()).all()


def test_cross_entropy_validates_inputs():
    with pytest.raises(ValueError):
        tf.cross_entropy(tf.zeros([2, 3]), tf.zeros([2]))
    with pytest.raises(IndexError):
        tf.cross_entropy(tf.zeros([2, 3]), tf.tensor([0, 3], dtype=tf.int32))


def test_composite_mlp():
    def mlp(x, w1, b1, w2, b2):
        return tf.cross_entropy(tf.relu(x @ w1 + b1) @ w2 + b2, tf.tensor([0, 2, 1, 2], dtype=tf.int32)).reshape([1])

    gradcheck(mlp, [uniform(4, 6), away_from_zero(6, 5), uniform(5), uniform(5, 3), uniform(3)])


def test_shared_inputs_accumulate_through_diamond():
    x = tf.tensor(np.array([2.0, 3.0], dtype=np.float32), requires_grad=True)
    y = x * x
    z = y + y * x
    z.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), 2 * x.numpy() + 3 * x.numpy() ** 2)


def test_grad_accumulates_across_backward_calls_and_can_be_reset():
    x = tf.tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    (x * 2.0).sum().backward()
    (x * 3.0).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [5, 5, 5])
    x.grad = None
    assert x.grad is None


def test_backward_twice_requires_retain_graph():
    x = tf.tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    loss = (x * x).sum()
    loss.backward(retain_graph=True)
    loss.backward()
    np.testing.assert_array_equal(x.grad.numpy(), [4, 4])
    with pytest.raises(RuntimeError):
        loss.backward()


def test_backward_validation():
    x = tf.tensor(np.ones((2, 2), dtype=np.float32), requires_grad=True)
    with pytest.raises(RuntimeError):
        (x * 2.0).backward()
    with pytest.raises(RuntimeError):
        tf.ones([2]).sum().backward()
    (x * 2.0).backward(tf.ones([2, 2]))
    np.testing.assert_array_equal(x.grad.numpy(), np.full((2, 2), 2))


def test_leaf_root_backward_accumulates_directly():
    x = tf.tensor(np.array([1.0], dtype=np.float32), requires_grad=True)
    x.backward()
    assert x.grad.item() == 1.0


def test_no_grad_context_and_decorator():
    x = tf.tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    with tf.no_grad():
        y = x * 2.0
        assert not tf.is_grad_enabled()
    assert tf.is_grad_enabled() and not y.requires_grad and y.grad_fn is None

    @tf.no_grad()
    def f(t):
        return t + 1.0

    assert not f(x).requires_grad
    assert (x * 2.0).requires_grad


def test_no_grad_restores_state_on_exception():
    with pytest.raises(RuntimeError):
        with tf.no_grad():
            raise RuntimeError
    assert tf.is_grad_enabled()


def test_detach_and_graph_metadata():
    x = tf.tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    y = x * 2.0
    assert x.is_leaf and not y.is_leaf and y.grad_fn == "MulBackward"
    d = y.detach()
    assert not d.requires_grad and d.shares_storage_with(y)
    assert not (d * 3.0).requires_grad


def test_graph_is_freed_when_unreferenced():
    tf.reset_arena_counters()
    before = tf.arena_stats()["bytes_in_use"]
    x = tf.tensor(np.ones(64, dtype=np.float32), requires_grad=True)
    for _ in range(20):
        loss = tf.exp(tf.tanh(x * 2.0)).sum()
        loss.backward()
    del loss
    gc.collect()
    assert tf.arena_stats()["bytes_in_use"] - before < 8 * 1024
