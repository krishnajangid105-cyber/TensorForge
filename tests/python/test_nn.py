import numpy as np
import pytest
import torch
import torch.nn.functional as F

import tensorforge as tf
from tensorforge import nn, optim
from test_gradcheck import away_from_zero, gradcheck, uniform

RNG = np.random.default_rng(7)
ATOL, RTOL = 1e-5, 1e-4


def randn(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def assign(param, array):
    param.copy_(tf.tensor(np.ascontiguousarray(array)))


def assert_close(actual, expected):
    np.testing.assert_allclose(actual.numpy(), expected.detach().numpy(), atol=ATOL, rtol=RTOL)


def run_both(tf_fn, torch_fn, x_np, projection_shape=None):
    """Runs both frameworks on the same input; returns (tf_out, torch_out, tf_x, torch_x) after backward."""
    tx = tf.tensor(x_np, requires_grad=True)
    px = torch.tensor(x_np, requires_grad=True)
    t_out, p_out = tf_fn(tx), torch_fn(px)
    weights = randn(*p_out.shape)
    (t_out * tf.tensor(weights)).sum().backward()
    (p_out * torch.tensor(weights)).sum().backward()
    return t_out, p_out, tx, px


@pytest.mark.parametrize("shape", [(4, 7), (3, 2, 7), (1, 7)])
@pytest.mark.parametrize("bias", [True, False])
def test_linear_matches_torch(shape, bias):
    mine, ref = nn.Linear(7, 5, bias=bias), torch.nn.Linear(7, 5, bias=bias)
    assign(mine.weight, ref.weight.detach().numpy())
    if bias:
        assign(mine.bias, ref.bias.detach().numpy())
    t_out, p_out, tx, px = run_both(mine, ref, randn(*shape))
    assert_close(t_out, p_out)
    assert_close(tx.grad, px.grad)
    assert_close(mine.weight.grad, ref.weight.grad)
    if bias:
        assert_close(mine.bias.grad, ref.bias.grad)


CONV_CASES = [
    dict(c=3, o=4, k=3, stride=1, padding=1, hw=(9, 8)),
    dict(c=2, o=5, k=3, stride=2, padding=0, hw=(11, 10)),
    dict(c=3, o=2, k=5, stride=2, padding=2, hw=(12, 12)),
    dict(c=4, o=3, k=1, stride=1, padding=0, hw=(6, 7)),
    dict(c=2, o=3, k=(2, 3), stride=1, padding=1, hw=(7, 9)),
    dict(c=1, o=2, k=3, stride=3, padding=1, hw=(10, 10)),
]


@pytest.mark.parametrize("cfg", CONV_CASES)
@pytest.mark.parametrize("bias", [True, False])
def test_conv2d_matches_torch(cfg, bias):
    mine = nn.Conv2D(cfg["c"], cfg["o"], cfg["k"], cfg["stride"], cfg["padding"], bias=bias)
    ref = torch.nn.Conv2d(cfg["c"], cfg["o"], cfg["k"], cfg["stride"], cfg["padding"], bias=bias)
    assign(mine.weight, ref.weight.detach().numpy())
    if bias:
        assign(mine.bias, ref.bias.detach().numpy())
    t_out, p_out, tx, px = run_both(mine, ref, randn(3, cfg["c"], *cfg["hw"]))
    assert_close(t_out, p_out)
    assert_close(tx.grad, px.grad)
    assert_close(mine.weight.grad, ref.weight.grad)
    if bias:
        assert_close(mine.bias.grad, ref.bias.grad)


def test_conv2d_validates_arguments():
    with pytest.raises(ValueError):
        tf.conv2d(tf.zeros([1, 3, 8, 8]), tf.zeros([2, 4, 3, 3]))
    with pytest.raises(ValueError):
        tf.conv2d(tf.zeros([1, 1, 2, 2]), tf.zeros([1, 1, 5, 5]))
    with pytest.raises(ValueError):
        tf.conv2d(tf.zeros([3, 8, 8]), tf.zeros([2, 3, 3, 3]))


@pytest.mark.parametrize("shape,dim", [((4, 6, 16), 16), ((5, 8), 8), ((3, 1, 32), 32)])
@pytest.mark.parametrize("eps", [1e-5, 1e-2])
def test_layernorm_matches_torch(shape, dim, eps):
    mine, ref = nn.LayerNorm(dim, eps), torch.nn.LayerNorm(dim, eps)
    scale, shift = randn(dim), randn(dim)
    assign(mine.weight, scale)
    assign(mine.bias, shift)
    with torch.no_grad():
        ref.weight.copy_(torch.tensor(scale))
        ref.bias.copy_(torch.tensor(shift))
    t_out, p_out, tx, px = run_both(mine, ref, randn(*shape) * 3 + 1)
    assert_close(t_out, p_out)
    assert_close(tx.grad, px.grad)
    assert_close(mine.weight.grad, ref.weight.grad)
    assert_close(mine.bias.grad, ref.bias.grad)


@pytest.mark.parametrize("batch,time,embed,heads", [(2, 6, 16, 4), (1, 5, 8, 1), (3, 9, 12, 3)])
def test_multihead_attention_matches_torch(batch, time, embed, heads):
    mine = nn.MultiHeadAttention(embed, heads, causal=True)
    qkv_w, qkv_b = randn(3 * embed, embed) * 0.3, randn(3 * embed) * 0.1
    proj_w, proj_b = randn(embed, embed) * 0.3, randn(embed) * 0.1
    assign(mine.qkv.weight, qkv_w)
    assign(mine.qkv.bias, qkv_b)
    assign(mine.proj.weight, proj_w)
    assign(mine.proj.bias, proj_b)

    t_params = [torch.tensor(a, requires_grad=True) for a in (qkv_w, qkv_b, proj_w, proj_b)]

    def torch_ref(x):
        qkv = F.linear(x, t_params[0], t_params[1]).reshape(batch, time, 3, heads, embed // heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.linear(context.transpose(1, 2).reshape(batch, time, embed), t_params[2], t_params[3])

    t_out, p_out, tx, px = run_both(mine, torch_ref, randn(batch, time, embed))
    assert_close(t_out, p_out)
    assert_close(tx.grad, px.grad)
    for mine_p, ref_p in zip((mine.qkv.weight, mine.qkv.bias, mine.proj.weight, mine.proj.bias), t_params):
        assert_close(mine_p.grad, ref_p.grad)


def test_attention_is_causal_and_validates_heads():
    attn = nn.MultiHeadAttention(8, 2, causal=True)
    x = randn(1, 6, 8)
    base = attn(tf.tensor(x)).numpy()
    changed = x.copy()
    changed[:, 4:] += 5.0
    np.testing.assert_allclose(attn(tf.tensor(changed)).numpy()[:, :4], base[:, :4], atol=1e-5)
    assert not np.allclose(attn(tf.tensor(changed)).numpy()[:, 4:], base[:, 4:])
    with pytest.raises(ValueError):
        nn.MultiHeadAttention(10, 3)


@pytest.mark.parametrize("kernel,stride", [(2, None), (3, 2), (2, 1), (4, 4)])
def test_maxpool_matches_torch(kernel, stride):
    mine = nn.MaxPool2D(kernel, stride)
    t_out, p_out, tx, px = run_both(mine, lambda x: F.max_pool2d(x, kernel, stride or kernel), randn(2, 3, 12, 11))
    assert_close(t_out, p_out)
    assert_close(tx.grad, px.grad)


def test_maxpool_first_max_wins_ties():
    x = tf.tensor(np.ones((1, 1, 2, 2), dtype=np.float32), requires_grad=True)
    nn.MaxPool2D(2)(x).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy().reshape(-1), [1, 0, 0, 0])


def test_embedding_matches_torch():
    mine = nn.Embedding(11, 6)
    table = randn(11, 6)
    assign(mine.weight, table)
    ref = torch.tensor(table, requires_grad=True)
    ids = RNG.integers(0, 11, size=(3, 5)).astype(np.int32)
    out = mine(tf.tensor(ids, dtype=tf.int32))
    expected = F.embedding(torch.tensor(ids, dtype=torch.long), ref)
    weights = randn(3, 5, 6)
    (out * tf.tensor(weights)).sum().backward()
    (expected * torch.tensor(weights)).sum().backward()
    assert_close(out, expected)
    assert_close(mine.weight.grad, ref.grad)
    with pytest.raises(IndexError):
        mine(tf.tensor([[11]], dtype=tf.int32))


def test_cross_entropy_module_flattens_leading_dims():
    logits = randn(2, 5, 7)
    targets = RNG.integers(0, 7, size=(2, 5)).astype(np.int32)
    tx = tf.tensor(logits, requires_grad=True)
    loss = nn.CrossEntropyLoss()(tx, tf.tensor(targets, dtype=tf.int32))
    loss.backward()
    px = torch.tensor(logits, requires_grad=True)
    expected = F.cross_entropy(px.reshape(-1, 7), torch.tensor(targets, dtype=torch.long).reshape(-1))
    expected.backward()
    np.testing.assert_allclose(loss.item(), expected.item(), atol=ATOL)
    assert_close(tx.grad, px.grad)


def test_conv_pool_layernorm_embedding_gradchecks():
    gradcheck(lambda x, w: tf.conv2d(x, w, 1, 1), [uniform(2, 2, 5, 5), uniform(3, 2, 3, 3)])
    gradcheck(lambda x, w: tf.conv2d(x, w, 2, 0), [uniform(1, 2, 7, 6), uniform(2, 2, 3, 2)])
    pool_in = np.arange(2 * 2 * 4 * 4, dtype=np.float32).reshape(2, 2, 4, 4)
    RNG.shuffle(pool_in.reshape(-1))
    gradcheck(lambda x: tf.max_pool2d(x * 0.05, 2), [pool_in])
    gradcheck(lambda x, w, b: tf.layer_norm(x, w, b, 1e-5), [uniform(4, 6, low=-2, high=2), away_from_zero(6), uniform(6)])
    ids = tf.tensor([[1, 3, 1], [0, 2, 3]], dtype=tf.int32)
    gradcheck(lambda w: tf.embedding(w, ids), [uniform(4, 3)])


def quadratic_setup():
    start = randn(6, 4)
    scales = RNG.uniform(0.5, 2.0, size=start.shape).astype(np.float32)
    return start, scales


@pytest.mark.parametrize("momentum,wd", [(0.0, 0.0), (0.9, 0.0), (0.9, 0.05)])
def test_sgd_matches_torch(momentum, wd):
    start, scales = quadratic_setup()
    mine = tf.tensor(start.copy(), requires_grad=True)
    ref = torch.tensor(start.copy(), requires_grad=True)
    opt_m, opt_r = optim.SGD([mine], 0.1, momentum, wd), torch.optim.SGD([ref], 0.1, momentum=momentum, weight_decay=wd)
    for _ in range(6):
        opt_m.zero_grad()
        opt_r.zero_grad()
        (mine * mine * tf.tensor(scales)).sum().backward()
        (ref * ref * torch.tensor(scales)).sum().backward()
        opt_m.step()
        opt_r.step()
    assert_close(mine, ref)


@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_adamw_matches_torch(wd):
    start, scales = quadratic_setup()
    mine = tf.tensor(start.copy(), requires_grad=True)
    ref = torch.tensor(start.copy(), requires_grad=True)
    opt_m = optim.AdamW([mine], lr=0.05, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    opt_r = torch.optim.AdamW([ref], lr=0.05, betas=(0.9, 0.99), eps=1e-8, weight_decay=wd)
    for _ in range(8):
        opt_m.zero_grad()
        opt_r.zero_grad()
        (mine * mine * tf.tensor(scales)).sum().backward()
        (ref * ref * torch.tensor(scales)).sum().backward()
        opt_m.step()
        opt_r.step()
    assert_close(mine, ref)


def test_optimizer_skips_params_without_grad_and_rejects_empty():
    p = tf.tensor(np.ones(3, dtype=np.float32), requires_grad=True)
    optim.AdamW([p]).step()
    np.testing.assert_array_equal(p.numpy(), [1, 1, 1])
    with pytest.raises(ValueError):
        optim.SGD([], lr=0.1)


def test_module_registry_and_modes():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(3, 4)
            self.blocks = nn.ModuleList([nn.Linear(4, 4), nn.LayerNorm(4)])
            self.shared = self.a.weight

    net = Net()
    names = [n for n, _ in net.named_parameters()]
    assert names == ["shared", "a.bias", "blocks.0.weight", "blocks.0.bias", "blocks.1.weight", "blocks.1.bias"]
    assert net.num_parameters() == 3 * 4 + 4 + 16 + 4 + 8  # shared weight counted once
    net.eval()
    assert not net.blocks[0].training
    net.train()
    assert net.a.training
    (net.a(tf.ones([2, 3])).sum()).backward()
    assert net.a.weight.grad is not None
    net.zero_grad()
    assert all(p.grad is None for p in net.parameters())
    assert len(nn.Sequential(nn.ReLU(), nn.Tanh())) == 2


def test_rng_is_seeded_and_well_formed():
    tf.manual_seed(42)
    a = (tf.rand([1000]).numpy(), tf.randn([1000]).numpy(), tf.randint(-3, 4, [1000]).numpy(), tf.randperm(50).numpy())
    tf.manual_seed(42)
    b = (tf.rand([1000]).numpy(), tf.randn([1000]).numpy(), tf.randint(-3, 4, [1000]).numpy(), tf.randperm(50).numpy())
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    u, n, ints, perm = a
    assert 0 <= u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 0.05
    big = tf.randn([200_000]).numpy()
    assert abs(big.mean()) < 0.02 and abs(big.std() - 1) < 0.02
    assert ints.min() >= -3 and ints.max() <= 3 and set(np.unique(ints)) == set(range(-3, 4))
    np.testing.assert_array_equal(np.sort(perm), np.arange(50))
    assert tf.randn([3]).shape == (3,) and tf.randn([0]).numel() == 0
    with pytest.raises(ValueError):
        tf.randint(5, 5, [2])


def test_index_select_argmax_and_helpers():
    x = tf.tensor(np.arange(12, dtype=np.float32).reshape(4, 3))
    idx = tf.tensor([3, 0, 0], dtype=tf.int32)
    np.testing.assert_array_equal(tf.index_select(x, idx).numpy(), x.numpy()[[3, 0, 0]])
    labels = tf.tensor([1, 2], dtype=tf.int32)
    np.testing.assert_array_equal(tf.index_select(labels, tf.tensor([1, 1], dtype=tf.int32)).numpy(), [2, 2])
    with pytest.raises(IndexError):
        tf.index_select(x, tf.tensor([4], dtype=tf.int32))
    scores = tf.tensor([[0.1, 0.9, 0.9], [3.0, -1.0, 2.0]])
    np.testing.assert_array_equal(tf.argmax(scores).numpy(), [1, 0])
    assert tf.count_equal(tf.argmax(scores), tf.tensor([1, 2], dtype=tf.int32)) == 1
    mask = tf.causal_mask(3, -5.0).numpy()
    np.testing.assert_array_equal(mask, np.triu(np.full((3, 3), -5.0, dtype=np.float32), 1))
    np.testing.assert_allclose(tf.from_u8(bytes([0, 255, 51, 102]), [2, 2], tf.float32, 1 / 255).numpy(),
                               [[0.0, 1.0], [0.2, 0.4]], atol=1e-6)
    assert tf.from_u8(bytes([7, 9]), [2], tf.int32).numpy().tolist() == [7, 9]
    with pytest.raises(ValueError):
        tf.from_u8(bytes(3), [2])


def test_dataloader_covers_every_sample_once():
    from tensorforge.data import DataLoader, TensorDataset

    xs = tf.tensor(np.arange(23, dtype=np.float32).reshape(23, 1))
    ys = tf.tensor(np.arange(23), dtype=tf.int32)
    ds = TensorDataset(xs, ys)
    plain = [b[1].numpy().tolist() for b in DataLoader(ds, 5)]
    assert sum(plain, []) == list(range(23)) and [len(b) for b in plain] == [5, 5, 5, 5, 3]
    shuffled = list(DataLoader(ds, 5, shuffle=True))
    seen = sorted(sum((b[1].numpy().tolist() for b in shuffled), []))
    assert seen == list(range(23))
    for x, y in shuffled:
        np.testing.assert_array_equal(x.numpy().reshape(-1), y.numpy())
    assert len(list(DataLoader(ds, 5, drop_last=True))) == 4 == len(DataLoader(ds, 5, drop_last=True))
    assert len(DataLoader(ds, 5)) == 5
    with pytest.raises(ValueError):
        TensorDataset(xs, tf.zeros([4]))


def test_synthetic_mnist_training_converges():
    from tensorforge.data import DataLoader, synthetic_mnist

    tf.manual_seed(3)
    train, test = synthetic_mnist(512, 256)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 32), nn.ReLU(), nn.Linear(32, 10))
    opt, loss_fn = optim.AdamW(model.parameters(), lr=3e-3), nn.CrossEntropyLoss()
    first = last = None
    for _ in range(4):
        for x, y in DataLoader(train, 64, shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            first = loss.item() if first is None else first
            last = loss.item()
    correct = sum(tf.count_equal(tf.argmax(model(x)), y) for x, y in DataLoader(test, 128))
    assert last < first * 0.2 and correct / 256 > 0.95
