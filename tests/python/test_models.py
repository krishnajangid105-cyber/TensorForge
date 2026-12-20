import numpy as np
import pytest

import tensorforge as tf
from tensorforge import nn, optim
from tensorforge.data import CharTokenizer
from tensorforge.models import MiniGPT

RNG = np.random.default_rng(5)


def test_arange_cat_and_gather_windows_match_numpy():
    np.testing.assert_array_equal(tf.arange(6).numpy(), np.arange(6))
    assert tf.arange(0).numel() == 0
    a, b = RNG.standard_normal((3, 4)).astype(np.float32), RNG.standard_normal((3, 2)).astype(np.float32)
    for dim in (1, -1):
        np.testing.assert_array_equal(tf.cat([tf.tensor(a), tf.tensor(b)], dim).numpy(), np.concatenate([a, b], 1))
    c = RNG.standard_normal((2, 4)).astype(np.float32)
    np.testing.assert_array_equal(tf.cat([tf.tensor(a), tf.tensor(c)], 0).numpy(), np.concatenate([a, c], 0))
    ints = tf.tensor([1, 2, 3], dtype=tf.int32)
    np.testing.assert_array_equal(tf.cat([ints, ints]).numpy(), [1, 2, 3, 1, 2, 3])
    np.testing.assert_array_equal(tf.cat([tf.tensor(a).T, tf.tensor(a).T], 0).numpy(), np.concatenate([a.T, a.T], 0))
    with pytest.raises(ValueError):
        tf.cat([tf.tensor(a), tf.tensor(c)], 1)
    with pytest.raises(ValueError):
        tf.cat([tf.tensor(a), ints])
    with pytest.raises(ValueError):
        tf.cat([], 0)

    data = tf.arange(20)
    windows = tf.gather_windows(data, tf.tensor([0, 7, 12], dtype=tf.int32), 5, 1)
    np.testing.assert_array_equal(windows.numpy(), [[1, 2, 3, 4, 5], [8, 9, 10, 11, 12], [13, 14, 15, 16, 17]])
    with pytest.raises(IndexError):
        tf.gather_windows(data, tf.tensor([16], dtype=tf.int32), 5, 0)
    with pytest.raises(IndexError):
        tf.gather_windows(data, tf.tensor([0], dtype=tf.int32), 5, -1)


def test_multinomial_respects_weights():
    tf.manual_seed(0)
    onehot = tf.tensor([[0.0, 0.0, 3.0], [5.0, 0.0, 0.0]])
    assert tf.multinomial(onehot).numpy().tolist() == [2, 0]
    draws = np.concatenate([tf.multinomial(tf.tensor([[0.1, 0.2, 0.7, 0.0]] * 1000)).numpy() for _ in range(20)])
    freq = np.bincount(draws, minlength=4) / draws.size
    np.testing.assert_allclose(freq, [0.1, 0.2, 0.7, 0.0], atol=0.015)
    for bad in ([[-1.0, 2.0]], [[0.0, 0.0]], [[1.0, float("nan")]]):
        with pytest.raises(ValueError):
            tf.multinomial(tf.tensor(bad))


@pytest.mark.parametrize("dtype,np_dtype", [(tf.float32, np.float32), (tf.int32, np.int32), (tf.int8, np.int8)])
def test_bytes_round_trip_including_non_contiguous(dtype, np_dtype):
    a = (RNG.standard_normal((4, 6)) * 20).astype(np_dtype)
    t = tf.tensor(a, dtype=dtype)
    np.testing.assert_array_equal(tf.from_bytes(t.tobytes(), [4, 6], dtype).numpy(), a)
    np.testing.assert_array_equal(tf.from_bytes(t.T.tobytes(), [6, 4], dtype).numpy(), a.T)
    with pytest.raises(ValueError):
        tf.from_bytes(t.tobytes(), [5, 6], dtype)


def test_save_load_round_trips_nested_structures(tmp_path):
    payload = {"w": tf.tensor(RNG.standard_normal((3, 2)).astype(np.float32)), "ids": tf.tensor([1, 2], dtype=tf.int32),
               "meta": {"step": 7, "name": "x", "pair": (1, 2.5)}, "list": [tf.ones([2]), 3]}
    tf.save(payload, tmp_path / "nested" / "ckpt.bin")
    back = tf.load(tmp_path / "nested" / "ckpt.bin")
    np.testing.assert_array_equal(back["w"].numpy(), payload["w"].numpy())
    assert back["ids"].dtype == tf.int32 and back["ids"].numpy().tolist() == [1, 2]
    assert back["meta"] == {"step": 7, "name": "x", "pair": (1, 2.5)}
    assert back["list"][0].numpy().tolist() == [1.0, 1.0] and back["list"][1] == 3


def test_module_state_dict_round_trip_and_validation():
    tf.manual_seed(1)
    src = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    dst = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 2))
    x = tf.randn([3, 4])
    assert not np.allclose(src(x).numpy(), dst(x).numpy())
    dst.load_state_dict(src.state_dict())
    np.testing.assert_array_equal(src(x).numpy(), dst(x).numpy())
    snapshot = src.state_dict()
    src.parameters()[0].copy_(tf.zeros(list(src.parameters()[0].shape)))
    assert snapshot["0.weight"].numpy().any(), "state_dict returns copies, not aliases"
    with pytest.raises(KeyError):
        dst.load_state_dict({"0.weight": snapshot["0.weight"]})
    wrong = dict(snapshot)
    wrong["0.weight"] = tf.zeros([2, 2])
    with pytest.raises(ValueError):
        dst.load_state_dict(wrong)


def test_adamw_state_round_trip_continues_identically():
    def run(resume_at):
        p = tf.tensor(np.array([1.0, -2.0, 3.0], dtype=np.float32), requires_grad=True)
        opt = optim.AdamW([p], lr=0.1)
        saved = None
        for i in range(6):
            if i == resume_at:
                state = saved
                p = tf.tensor(saved["p"].numpy(), requires_grad=True)
                opt = optim.AdamW([p], lr=0.1)
                opt.load_state_dict(state["opt"])
            opt.zero_grad()
            (p * p).sum().backward()
            opt.step()
            if i == 2:
                saved = {"p": p.clone(), "opt": opt.state_dict()}
        return p.numpy()

    np.testing.assert_array_equal(run(resume_at=-1), run(resume_at=3))


def test_clip_grad_norm():
    a = tf.tensor(np.array([3.0, 0.0], dtype=np.float32), requires_grad=True)
    b = tf.tensor(np.array([0.0, 4.0], dtype=np.float32), requires_grad=True)
    (a * a * 0.5 * 2.0 + b * b * 0.5 * 2.0).sum().backward()  # grads are (6, 0) and (0, 8): norm 10
    norm = optim.clip_grad_norm_([a, b], 5.0)
    assert abs(norm - 10.0) < 1e-4
    total = float(np.sqrt((a.grad.numpy() ** 2).sum() + (b.grad.numpy() ** 2).sum()))
    assert abs(total - 5.0) < 1e-3
    assert optim.clip_grad_norm_([a, b], 100.0) == pytest.approx(5.0, abs=1e-3)
    np.testing.assert_allclose(a.grad.numpy(), [3.0, 0.0], atol=1e-3)


def test_char_tokenizer():
    text = "hello, wörld\n"
    tok = CharTokenizer(text)
    ids = tok.encode(text)
    assert ids.dtype == tf.int32 and ids.shape == (len(text),)
    assert tok.decode(ids) == text and tok.vocab_size == len(set(text))
    assert tok.decode(ids[:5].contiguous()) == "hello"
    with pytest.raises(KeyError):
        tok.encode("z")
    with pytest.raises(ValueError):
        CharTokenizer("".join(chr(i) for i in range(300)))


def tiny_gpt(**kwargs):
    cfg = dict(vocab_size=23, block_size=16, n_layer=2, n_head=2, n_embd=16)
    cfg.update(kwargs)
    return MiniGPT(**cfg)


def test_minigpt_shapes_and_parameter_count():
    tf.manual_seed(0)
    model = tiny_gpt()
    ids = tf.randint(0, 23, [3, 10])
    assert model(ids).shape == (3, 10, 23)
    e, v, b, layers = 16, 23, 16, 2
    block = 2 * e + (e * 3 * e + 3 * e) + (e * e + e) + 2 * e + (e * 4 * e + 4 * e) + (4 * e * e + e)
    assert model.num_parameters() == v * e + b * e + layers * block + 2 * e + e * v
    with pytest.raises(ValueError):
        model(tf.randint(0, 23, [1, 17]))


def test_minigpt_is_causal():
    tf.manual_seed(1)
    model = tiny_gpt()
    ids = RNG.integers(0, 23, size=(2, 12)).astype(np.int32)
    changed = ids.copy()
    changed[:, 7:] = (changed[:, 7:] + 5) % 23
    with tf.no_grad():
        base = model(tf.tensor(ids, dtype=tf.int32)).numpy()
        other = model(tf.tensor(changed, dtype=tf.int32)).numpy()
    np.testing.assert_allclose(base[:, :7], other[:, :7], atol=1e-5)
    assert not np.allclose(base[:, 7:], other[:, 7:])


def test_minigpt_generate_is_valid_and_reproducible():
    tf.manual_seed(2)
    model = tiny_gpt(block_size=8)
    prompt = tf.randint(0, 23, [2, 3])
    tf.manual_seed(9)
    first = model.generate(prompt, 20, temperature=0.9)
    tf.manual_seed(9)
    second = model.generate(prompt, 20, temperature=0.9)
    assert first.shape == (2, 23) and first.dtype == tf.int32, "generation can exceed block_size by cropping the context"
    np.testing.assert_array_equal(first.numpy(), second.numpy())
    np.testing.assert_array_equal(first.numpy()[:, :3], prompt.numpy())
    assert first.numpy().min() >= 0 and first.numpy().max() < 23
    cold = model.generate(prompt, 5, temperature=1e-3)
    again = model.generate(prompt, 5, temperature=1e-3)
    np.testing.assert_array_equal(cold.numpy(), again.numpy())


def test_minigpt_memorizes_a_repeating_pattern():
    tf.manual_seed(3)
    pattern = "abcdefgh" * 40
    tok = CharTokenizer(pattern)
    data = tok.encode(pattern)
    model = MiniGPT(tok.vocab_size, 16, 2, 2, 32)
    opt, loss_fn = optim.AdamW(model.parameters(), lr=5e-3), nn.CrossEntropyLoss()
    first = last = None
    for _ in range(60):
        starts = tf.randint(0, data.shape[0] - 17, [16])
        x, y = tf.gather_windows(data, starts, 16), tf.gather_windows(data, starts, 16, 1)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optim.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        first = loss.item() if first is None else first
        last = loss.item()
    assert first > 1.8 and last < 0.5, (first, last)
    sample = tok.decode(model.generate(tok.encode("abcd").reshape([1, -1]), 12, 0.2)[0])
    assert sample.startswith("abcdefgh")
