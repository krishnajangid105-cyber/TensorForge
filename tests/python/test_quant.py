import time

import numpy as np
import pytest

import tensorforge as tf
from tensorforge import nn, optim
from tensorforge.data import DataLoader, synthetic_mnist

RNG = np.random.default_rng(99)


def rand(*shape, scale=1.0):
    return (RNG.standard_normal(shape) * scale).astype(np.float32)


def reference_quantize(x, axis=None):
    if axis is None:
        amax = np.abs(x).max()
        scale = np.float32(1.0 if amax == 0 else amax / np.float32(127))
        return np.clip(np.rint(x / scale), -127, 127).astype(np.int8), np.array([scale], dtype=np.float32)
    moved = np.moveaxis(x, axis, 0).reshape(x.shape[axis], -1)
    amax = np.abs(moved).max(axis=1)
    scale = np.where(amax == 0, 1.0, amax / np.float32(127)).astype(np.float32)
    shape = [1] * x.ndim
    shape[axis] = -1
    return np.clip(np.rint(x / scale.reshape(shape)), -127, 127).astype(np.int8), scale


@pytest.mark.parametrize("shape", [(1,), (17,), (4, 9), (3, 5, 7), (64, 64)])
def test_per_tensor_matches_reference_and_error_bound(shape):
    x = rand(*shape, scale=3.0)
    q, s = tf.quantize(tf.tensor(x))
    ref_q, ref_s = reference_quantize(x)
    np.testing.assert_allclose(s.numpy(), ref_s, rtol=1e-7)
    np.testing.assert_array_equal(q.numpy(), ref_q)
    assert q.numpy().min() >= -127 and q.numpy().max() <= 127
    assert np.abs(q.numpy()).max() == 127, "the largest magnitude maps to the extreme code"
    err = np.abs(tf.dequantize(q, s).numpy() - x)
    assert err.max() <= s.numpy()[0] / 2 * (1 + 1e-5)


def test_per_tensor_edge_cases():
    q, s = tf.quantize(tf.zeros([3, 3]))
    assert s.numpy().tolist() == [1.0] and not q.numpy().any()
    q, s = tf.quantize(tf.tensor(np.array([-2.0, 2.0, 0.5], dtype=np.float32)))
    np.testing.assert_array_equal(q.numpy(), [-127, 127, 32])
    with pytest.raises(ValueError):
        tf.quantize(tf.tensor(np.array([1.0, np.nan], dtype=np.float32)))
    with pytest.raises(ValueError):
        tf.quantize(tf.zeros([2], dtype=tf.int32))
    strided = tf.tensor(rand(6, 8)).T
    q2, _ = tf.quantize(strided)
    np.testing.assert_array_equal(q2.numpy(), reference_quantize(strided.numpy())[0])


@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_per_channel_matches_reference_and_error_bound(axis):
    x = rand(5, 6, 7) * RNG.uniform(0.1, 20, size=(5, 6, 7)).astype(np.float32)
    q, s = tf.quantize(tf.tensor(x), axis)
    ref_q, ref_s = reference_quantize(x, axis % 3)
    np.testing.assert_allclose(s.numpy(), ref_s, rtol=1e-6)
    np.testing.assert_array_equal(q.numpy(), ref_q)
    shape = [1, 1, 1]
    shape[axis % 3] = -1
    err = np.abs(tf.dequantize(q, s, axis).numpy() - x)
    assert (err <= s.numpy().reshape(shape) / 2 * (1 + 1e-5)).all()


def test_per_channel_beats_per_tensor_on_skewed_rows():
    w = rand(32, 64)
    w[::2] *= 50.0
    qt, st = tf.quantize(tf.tensor(w))
    qc, sc = tf.quantize(tf.tensor(w), 0)
    err_tensor = np.abs(tf.dequantize(qt, st).numpy() - w)[1::2].mean()
    err_channel = np.abs(tf.dequantize(qc, sc, 0).numpy() - w)[1::2].mean()
    assert err_channel < err_tensor / 10


def test_dequantize_validation():
    q, s = tf.quantize(tf.tensor(rand(4, 3)), 0)
    with pytest.raises(ValueError):
        tf.dequantize(q, s)
    with pytest.raises(ValueError):
        tf.dequantize(q, s, 1)
    with pytest.raises(IndexError):
        tf.dequantize(q, s, 2)
    with pytest.raises(IndexError):
        tf.quantize(tf.tensor(rand(2, 2)), 2)


def int8_matrix(rows, cols, fill=None):
    if fill is not None:
        return np.full((rows, cols), fill, dtype=np.int8)
    return RNG.integers(-127, 128, size=(rows, cols), dtype=np.int8)


@pytest.mark.parametrize("m", [1, 2, 3, 7, 16])
@pytest.mark.parametrize("n", [1, 3, 4, 5, 9, 32])
@pytest.mark.parametrize("k", [1, 15, 16, 17, 31, 32, 33, 64, 65, 300])
def test_int8_matmul_is_exact_for_every_tile_remainder(m, n, k):
    a, b = int8_matrix(m, k), int8_matrix(n, k)
    expected = a.astype(np.int32) @ b.astype(np.int32).T
    got = tf.int8_matmul(tf.from_numpy(a), tf.from_numpy(b))
    assert got.dtype == tf.int32
    np.testing.assert_array_equal(got.numpy(), expected)


def test_int8_matmul_extremes_do_not_overflow_and_validates():
    for fill_a, fill_b in [(127, 127), (-127, 127), (-127, -127)]:
        a, b = int8_matrix(3, 8192, fill_a), int8_matrix(5, 8192, fill_b)
        np.testing.assert_array_equal(
            tf.int8_matmul(tf.from_numpy(a), tf.from_numpy(b)).numpy(), a.astype(np.int32) @ b.astype(np.int32).T
        )
    with pytest.raises(ValueError):
        tf.int8_matmul(tf.from_numpy(int8_matrix(2, 5)), tf.from_numpy(int8_matrix(2, 6)))
    with pytest.raises(ValueError):
        tf.int8_matmul(tf.zeros([2, 3]), tf.from_numpy(int8_matrix(2, 3)))
    with pytest.raises(ValueError):
        tf.int8_matmul(tf.from_numpy(int8_matrix(1, 140_000)), tf.from_numpy(int8_matrix(1, 140_000)))
    assert tf.int8_matmul(tf.from_numpy(np.zeros((2, 0), dtype=np.int8)), tf.from_numpy(np.zeros((3, 0), dtype=np.int8))).numpy().tolist() == [[0] * 3] * 2


@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
def test_qmatmul_equals_dequantized_float_matmul(per_channel, use_bias):
    x, w, bias = rand(9, 70), rand(13, 70), rand(13)
    xq, xs = tf.quantize(tf.tensor(x))
    wq, ws = tf.quantize(tf.tensor(w), 0 if per_channel else None)
    got = tf.qmatmul(xq, float(xs.numpy()[0]), wq, ws, tf.tensor(bias) if use_bias else None)
    ref = tf.dequantize(xq, xs).numpy().astype(np.float64) @ tf.dequantize(wq, ws, 0 if per_channel else None).numpy().astype(np.float64).T
    if use_bias:
        ref = ref + bias
    np.testing.assert_allclose(got.numpy(), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("per_channel", [True, False])
def test_quantized_linear_error_is_within_analytic_bound(per_channel):
    x, w, bias = rand(6, 5, 96), rand(40, 96, scale=0.3), rand(40)
    wq, ws = tf.quantize(tf.tensor(w), 0 if per_channel else None)
    got = tf.quantized_linear(tf.tensor(x), wq, ws, tf.tensor(bias)).numpy()
    exact = x @ w.T + bias
    assert got.shape == exact.shape
    sx = np.abs(x).max() / 127
    sw = ws.numpy() if per_channel else np.full(40, ws.numpy()[0])
    # |xw - (x+dx)(w+dw)| <= |x||dw| + |w||dx| + |dx||dw| with |dx| <= sx/2 and |dw| <= sw/2, summed over k
    bound = (np.abs(x).sum(-1, keepdims=True) * sw / 2) + (np.abs(w).sum(-1) * sx / 2) + 96 * sx * sw / 4
    assert (np.abs(got - exact) <= bound + 1e-4).all()
    assert np.abs(got - exact).mean() < 0.02 * np.abs(exact).mean() + 0.02


def test_quantized_linear_validation():
    wq, ws = tf.quantize(tf.tensor(rand(4, 8)), 0)
    with pytest.raises(ValueError):
        tf.quantized_linear(tf.zeros([3, 7]), wq, ws)
    with pytest.raises(ValueError):
        tf.quantized_linear(tf.zeros([3, 8]), wq, tf.zeros([3]))
    with pytest.raises(ValueError):
        tf.quantized_linear(tf.zeros([3, 8]), wq, ws, tf.zeros([5]))


def test_quantize_model_replaces_linears_and_leaves_original_intact():
    tf.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    qmodel = tf.quantize_model(model)
    assert isinstance(qmodel[0], tf.QuantizedLinear) and isinstance(qmodel[2], tf.QuantizedLinear)
    assert isinstance(model[0], nn.Linear) and isinstance(model[2], nn.Linear)
    assert qmodel.parameters() == [], "quantized weights are not trainable parameters"
    assert len(model.parameters()) == 4
    x = tf.randn([5, 8])
    with tf.no_grad():
        np.testing.assert_allclose(qmodel(x).numpy(), model(x).numpy(), atol=0.1)
    np.testing.assert_allclose(qmodel[0].dequantized_weight().numpy(), model[0].weight.numpy(), atol=0.02)
    assert not qmodel[0].weight_q.requires_grad


def test_quantize_model_covers_attention_and_keeps_other_modules():
    tf.manual_seed(1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(32)
            self.attn = nn.MultiHeadAttention(32, 4)
            self.head = nn.Linear(32, 10)

        def forward(self, x):
            return self.head(self.attn(self.norm(x)))

    block = Block()
    qblock = tf.quantize_model(block, per_channel=True)
    assert isinstance(qblock.attn.qkv, tf.QuantizedLinear) and isinstance(qblock.head, tf.QuantizedLinear)
    assert qblock.norm is block.norm and isinstance(block.attn.qkv, nn.Linear)
    x = tf.randn([2, 9, 32])
    with tf.no_grad():
        ref, got = block(x).numpy(), qblock(x).numpy()
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < 0.05, rel


def train_mlp():
    tf.manual_seed(7)
    train, test = synthetic_mnist(1024, 512, noise=1.2)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10))
    opt, loss_fn = optim.AdamW(model.parameters(), lr=2e-3), nn.CrossEntropyLoss()
    for _ in range(4):
        for x, y in DataLoader(train, 64, shuffle=True):
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
    return model, test


def accuracy(model, dataset):
    with tf.no_grad():
        return sum(tf.count_equal(tf.argmax(model(x)), y) for x, y in DataLoader(dataset, 128)) / len(dataset)


def latency_ms(fn, reps=30):
    fn()
    start = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - start) / reps * 1e3


@pytest.mark.parametrize("per_channel", [True, False])
def test_trained_mlp_int8_keeps_accuracy_and_shrinks_weights(per_channel):
    model, test = train_mlp()
    qmodel = tf.quantize_model(model, per_channel=per_channel)
    fp32_acc, int8_acc = accuracy(model, test), accuracy(qmodel, test)
    assert fp32_acc > 0.9, "the FP32 baseline must actually be trained"
    assert fp32_acc - int8_acc <= 0.02, (fp32_acc, int8_acc)

    x = test.batch(slice(0, 256))[0]
    with tf.no_grad():
        ref, got = model(x).numpy(), qmodel(x).numpy()
    assert (ref.argmax(1) == got.argmax(1)).mean() >= 0.97
    assert np.abs(got - ref).max() < 0.1 * np.abs(ref).max()

    fp32_bytes = sum(p.numel() * 4 for p in model.parameters() if p.ndim == 2)
    int8_bytes = sum(m.weight_q.numel() for m in qmodel._modules.values() if isinstance(m, tf.QuantizedLinear))
    assert int8_bytes * 4 == fp32_bytes

    with tf.no_grad():
        fp32_ms = latency_ms(lambda: model(x))
        int8_ms = latency_ms(lambda: qmodel(x))
    print(f"\nMLP per_channel={per_channel}: acc fp32={fp32_acc:.4f} int8={int8_acc:.4f} | latency fp32={fp32_ms:.3f}ms int8={int8_ms:.3f}ms")
    assert int8_ms < 20 * fp32_ms, "int8 path must not be pathologically slower"


def test_transformer_logits_survive_quantization():
    tf.manual_seed(3)

    class TinyLM(nn.Module):
        def __init__(self, vocab=40, dim=48, heads=4, layers=2):
            super().__init__()
            self.tok = nn.Embedding(vocab, dim, std=0.1)
            self.blocks = nn.ModuleList()
            for _ in range(layers):
                self.blocks.append(nn.Sequential(nn.LayerNorm(dim), nn.MultiHeadAttention(dim, heads)))
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab)

        def forward(self, ids):
            h = self.tok(ids)
            for block in self.blocks:
                h = h + block(h)
            return self.head(self.norm(h))

    model = TinyLM()
    qmodel = tf.quantize_model(model)
    ids = tf.randint(0, 40, [4, 24])
    with tf.no_grad():
        ref, got = model(ids).numpy(), qmodel(ids).numpy()
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < 0.05, rel
    assert (ref.argmax(-1) == got.argmax(-1)).mean() >= 0.9
