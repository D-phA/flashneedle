"""INT8 KV format + oracle checks (CPU only)."""
import numpy as np
import pytest

from quantization_reference import quantize_int8


def test_int8_known_codes_and_ties_to_even():
    x = np.array([[-127, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127]], dtype=np.float32)
    packed = quantize_int8(x, 8)
    np.testing.assert_array_equal(packed.scales, [[1]])
    np.testing.assert_array_equal(packed.codes, [[-127, -2, -2, 0, 0, 2, 2, 127]])
    np.testing.assert_array_equal(packed.reconstruct(), packed.codes.astype(np.float32))


@pytest.mark.parametrize("width,group", [(1, 64), (17, 16), (64, 64), (65, 64), (128, 32)])
def test_int8_error_bound_and_real_storage(width, group):
    x = np.random.default_rng(width).normal(size=(2, 3, 5, width)).astype(np.float32)
    packed = quantize_int8(x, group)
    assert packed.codes.shape == x.shape and packed.codes.dtype == np.int8
    assert packed.scales.shape == x.shape[:-1] + ((width + group - 1) // group,)
    assert packed.scales.dtype == np.float32
    # Half a step plus FP32 division/multiplication rounding allowance.
    bounds = np.repeat(packed.scales, group, axis=-1)[..., :width] * 0.50001
    assert np.all(np.abs(packed.reconstruct() - x) <= bounds)
    assert packed.nbytes == x.size + 4 * np.prod(packed.scales.shape)
    assert np.max(np.abs(packed.codes.astype(np.int16))) <= 127


def test_int8_zero_groups_and_subnormals_are_defined():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    x = np.array([[0, 0, 0, 0], [tiny, -tiny, 0, 0]], dtype=np.float32)
    packed = quantize_int8(x, 4)
    assert packed.scales[0, 0] == 1
    assert packed.scales[1, 0] == np.finfo(np.float32).tiny
    np.testing.assert_array_equal(packed.codes, np.zeros_like(x, dtype=np.int8))


def test_int8_prefix_is_unchanged_by_future_appends_and_page_order():
    x = np.random.default_rng(904).normal(size=(2, 3, 7, 17)).astype(np.float32)
    full = quantize_int8(x, 16)
    for end in [1, 3, 7]:
        prefix = quantize_int8(x[:, :, :end], 16)
        np.testing.assert_array_equal(prefix.codes, full.codes[:, :, :end])
        np.testing.assert_array_equal(prefix.scales, full.scales[:, :, :end])
    order = [4, 0, 6, 1, 3, 5, 2]
    shuffled = quantize_int8(x[:, :, order], 16)
    np.testing.assert_array_equal(shuffled.codes, full.codes[:, :, order])
    np.testing.assert_array_equal(shuffled.scales, full.scales[:, :, order])


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_int8_invalid_group_size(bad):
    with pytest.raises(ValueError, match="group_size"):
        quantize_int8(np.ones((3, 5), dtype=np.float32), bad)


@pytest.mark.parametrize("x", [np.array([np.nan]), np.array([np.inf]), np.empty((2, 0)), np.array(1)])
def test_int8_invalid_values_and_shape(x):
    with pytest.raises(ValueError, match="finite"):
        quantize_int8(x)
