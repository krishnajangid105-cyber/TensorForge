import gc

import numpy as np
import pytest

import tensorforge as tf


def assert_same_layout(t, a):
    """Shape and byte strides must match NumPy; size-1 dims have arbitrary strides."""
    assert tuple(t.shape) == a.shape
    got = t.numpy()
    np.testing.assert_array_equal(got, a)
    for dim, (s_t, s_a) in enumerate(zip(got.strides, a.strides)):
        if a.shape[dim] > 1:
            assert s_t == s_a, f"stride mismatch on dim {dim}"


@pytest.fixture
def base():
    return np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)


def test_from_numpy_is_zero_copy(base):
    t = tf.from_numpy(base)
    assert t.data_ptr() == base.ctypes.data
    base[0, 0, 0] = -7.0
    assert t.numpy()[0, 0, 0] == -7.0
    t.numpy()[1, 1, 1] = 99.0
    assert base[1, 1, 1] == 99.0


def test_non_contiguous_input_is_zero_copy(base):
    view = base.transpose(2, 0, 1)
    t = tf.from_numpy(view)
    assert t.data_ptr() == view.ctypes.data
    assert not t.is_contiguous()
    assert_same_layout(t, view)


def test_negative_stride_input_is_zero_copy(base):
    view = base[::-1, ::2]
    t = tf.from_numpy(view)
    assert t.data_ptr() == view.ctypes.data
    assert_same_layout(t, view)


def test_read_only_input_is_copied(base):
    base.setflags(write=False)
    t = tf.from_numpy(base)
    assert t.data_ptr() != base.ctypes.data
    np.testing.assert_array_equal(t.numpy(), base)


def test_numpy_outlives_source_references(base):
    t = tf.from_numpy(base.copy())
    out = t.numpy()
    del t
    gc.collect()
    np.testing.assert_array_equal(out, base)


def test_unsupported_dtype_rejected():
    with pytest.raises(TypeError):
        tf.from_numpy(np.zeros(3, dtype=np.float64))


@pytest.mark.parametrize("dtype,np_dtype", [(tf.int8, np.int8), (tf.int32, np.int32), (tf.float32, np.float32)])
def test_dtype_round_trip(dtype, np_dtype):
    a = (np.arange(12) - 4).astype(np_dtype).reshape(3, 4)
    t = tf.tensor(a, dtype=dtype)
    assert t.dtype == dtype
    assert t.numpy().dtype == np_dtype
    np.testing.assert_array_equal(t.numpy(), a)


KEYS = [
    np.s_[1],
    np.s_[-1],
    np.s_[:, 2],
    np.s_[::2],
    np.s_[::-1],
    np.s_[1:3, ::-1],
    np.s_[..., 0],
    np.s_[None, 1:],
    np.s_[:, None, 2:5],
    np.s_[::-2, 1],
    np.s_[1:3, 2, ::3],
    np.s_[5:1],
    np.s_[-3:-1, :, 1:100],
    np.s_[..., None],
    np.s_[0, ..., 1],
    np.s_[np.int64(2)],
]


@pytest.mark.parametrize("key", KEYS)
def test_getitem_matches_numpy(base, key):
    t = tf.from_numpy(base)
    assert_same_layout(t[key], base[key])
    assert t[key].shares_storage_with(t)


def test_getitem_errors(base):
    t = tf.from_numpy(base)
    with pytest.raises(IndexError):
        t[4]
    with pytest.raises(IndexError):
        t[0, 0, 0, 0]
    with pytest.raises(IndexError):
        t[..., ...]
    with pytest.raises(ValueError):
        t[::0]


def test_transpose_permute(base):
    t = tf.from_numpy(base)
    assert_same_layout(t.transpose(0, 2), base.transpose(2, 1, 0))
    assert_same_layout(t.transpose(-1, -2), np.swapaxes(base, -1, -2))
    assert_same_layout(t.permute([1, 2, 0]), base.transpose(1, 2, 0))
    assert_same_layout(t.T, base.T)
    with pytest.raises(ValueError):
        t.permute([0, 0, 1])


def test_view_and_reshape(base):
    t = tf.from_numpy(base)
    assert_same_layout(t.view([20, 6]), base.reshape(20, 6))
    assert_same_layout(t.view([-1, 3]), base.reshape(-1, 3))
    assert t.view([120]).shares_storage_with(t)

    tr = t.transpose(0, 2)
    with pytest.raises(ValueError):
        tr.view([120])
    r = tr.reshape([120])
    np.testing.assert_array_equal(r.numpy(), base.transpose(2, 1, 0).reshape(120))
    assert not r.shares_storage_with(t)

    sliced = t[:, :, :3]
    assert sliced.view([4, 5, 3]).shares_storage_with(t)
    assert_same_layout(sliced.view([20, 3]), base[:, :, :3].reshape(20, 3))
    with pytest.raises(ValueError):
        t.view([7, -1])


def test_view_after_slice_with_unit_dims():
    a = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4)
    t = tf.from_numpy(a)
    assert_same_layout(t[:, :, ::2].view([2, 2, 4]), a[:, :, ::2].reshape(2, 2, 4))


def test_unsqueeze_squeeze(base):
    t = tf.from_numpy(base)
    assert_same_layout(t.unsqueeze(1), np.expand_dims(base, 1))
    assert_same_layout(t.unsqueeze(-1), np.expand_dims(base, -1))
    one = t[:1, :, None]
    assert_same_layout(one.squeeze(), base[:1, :, None].squeeze())
    assert tuple(one.squeeze(0).shape) == (5, 1, 6)


def test_contiguous_and_clone(base):
    t = tf.from_numpy(base)
    tr = t.transpose(0, 1)
    assert not tr.is_contiguous()
    c = tr.contiguous()
    assert c.is_contiguous() and not c.shares_storage_with(t)
    np.testing.assert_array_equal(c.numpy(), base.transpose(1, 0, 2))
    assert t.contiguous().shares_storage_with(t)

    cl = t.clone()
    cl.numpy()[0, 0, 0] = -1
    assert base[0, 0, 0] == 0


@pytest.mark.parametrize(
    "src,dst",
    [((3, 1), (3, 4)), ((1,), (5, 2, 3)), ((4, 1, 6), (2, 4, 5, 6)), ((), (3, 3)), ((2, 3), (2, 3))],
)
def test_broadcast_to_matches_numpy(src, dst):
    a = np.arange(max(int(np.prod(src)), 1), dtype=np.float32).reshape(src)
    t = tf.from_numpy(a).broadcast_to(list(dst))
    expected = np.broadcast_to(a, dst)
    np.testing.assert_array_equal(t.numpy(), expected)
    assert tuple(t.numpy().strides) == expected.strides


@pytest.mark.parametrize(
    "a,b",
    [((3, 1), (1, 4)), ((5,), (2, 1)), ((), (2, 3)), ((8, 1, 6, 1), (7, 1, 5)), ((2, 3), (2, 3))],
)
def test_broadcast_shapes_match_numpy(a, b):
    assert tf.broadcast_shapes(list(a), list(b)) == np.broadcast_shapes(a, b)


@pytest.mark.parametrize("a,b", [((3,), (4,)), ((2, 3), (3, 2)), ((5, 1, 2), (5, 3, 3))])
def test_broadcast_shapes_errors(a, b):
    with pytest.raises(ValueError):
        tf.broadcast_shapes(list(a), list(b))
    with pytest.raises(ValueError):
        np.broadcast_shapes(a, b)


def test_broadcast_to_rejects_incompatible():
    t = tf.zeros([3, 2])
    with pytest.raises(ValueError):
        t.broadcast_to([3, 3])
    with pytest.raises(ValueError):
        t.broadcast_to([2])


def test_factories():
    assert np.all(tf.zeros([2, 3]).numpy() == 0)
    assert np.all(tf.ones([2, 3]).numpy() == 1)
    assert np.all(tf.full([4], 2.5).numpy() == 2.5)
    assert tf.ones([3], dtype=tf.int8).numpy().dtype == np.int8
    assert tf.empty([0, 3]).numel() == 0
    assert tf.zeros([]).item() == 0.0


def test_arena_reuse_and_alignment():
    tf.reset_arena_counters()
    first = tf.zeros([100])
    ptr = first.data_ptr()
    assert ptr % 32 == 0
    del first
    gc.collect()
    second = tf.zeros([90])
    assert second.data_ptr() == ptr
    stats = tf.arena_stats()
    assert stats["allocations"] == 2
    assert stats["reuse_hits"] >= 1


def test_arena_heap_fallback_for_large_tensors():
    tf.reset_arena_counters()
    big = tf.zeros([1024, 1024])
    assert big.data_ptr() % 32 == 0
    assert tf.arena_stats()["heap_allocations"] == 1


def test_scalar_and_misc():
    t = tf.tensor(3.5)
    assert t.item() == 3.5 and t.ndim == 0
    assert len(tf.zeros([4, 2])) == 4
    with pytest.raises(TypeError):
        len(t)
    with pytest.raises(ValueError):
        tf.zeros([2]).item()
    assert tf.tensor([1.0], requires_grad=True).requires_grad
    assert "tensor(" in repr(tf.ones([2]))
