"""Integer, boolean, half precision, and NaN images must give the numbers of their float64 version."""

import itertools
import warnings

import dask.array as da
import numpy as np
import pytest
import torch
from scipy.ndimage import convolve1d, gaussian_filter

from ocdkit.array import (
    correct_illumination, moving_average, quantile_rescale, rescale, to_16_bit, to_8_bit,
)
from ocdkit.utils.gpu import is_same_dtype

DTYPES = [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.bool_, np.float16]
BACKENDS = {"numpy": np.asarray, "torch": torch.tensor, "dask": lambda a: da.from_array(a, chunks=8)}


def _image(dtype, shape=(3, 20, 21)):
    """Random values over the full range of *dtype*, with both ends of it present."""
    rng = np.random.default_rng(0)
    if dtype is np.bool_:
        return rng.random(shape) > 0.5
    if np.issubdtype(dtype, np.floating):
        image = rng.uniform(np.finfo(dtype).min, np.finfo(dtype).max, shape)
    else:
        info = np.iinfo(dtype)
        image = rng.integers(info.min, info.max, shape, dtype, endpoint=True)
        image.reshape(-1)[:2] = info.min, info.max
    return image.astype(dtype)


def _reference(image, axis=None):
    image = image.astype(np.float64)
    low, high = image.min(axis, keepdims=True), image.max(axis, keepdims=True)
    return (image - low) / (high - low)


@pytest.mark.parametrize("backend", BACKENDS)
class TestRescale:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_every_type(self, dtype, backend):
        image = _image(dtype)
        x = BACKENDS[backend](image)
        np.testing.assert_allclose(np.asarray(rescale(x)), _reference(image), atol=1e-6)
        per_channel = _reference(image, axis=(1, 2))
        np.testing.assert_allclose(np.asarray(rescale(x, exclude_dims=0)), per_channel, atol=1e-6)

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_bit_conversions(self, dtype, backend):
        image = _image(dtype)
        for convert, out_type in ((to_8_bit, np.uint8), (to_16_bit, np.uint16)):
            out = convert(BACKENDS[backend](image))
            assert out.dtype == out_type and out.min() == 0 and out.max() == np.iinfo(out_type).max
            # one level apart at most: dask divides in float64, and the cast truncates
            np.testing.assert_allclose(out, convert(image.astype(np.float64)), rtol=0, atol=1)

    def test_limits_inside_the_data(self, backend):
        x = BACKENDS[backend](np.array([0, 50, 100, 200], np.uint8))
        for low, high in ((np.uint8(50), np.uint8(150)), (50, 150), (50.0, 150.0)):
            np.testing.assert_allclose(np.asarray(rescale(x, floor=low, ceiling=high)), [-0.5, 0, 0.5, 1.5])
        x = BACKENDS[backend](np.array([-30000, 0, 30000], np.int16))
        limits = np.int16(-30000), np.int16(30000)
        np.testing.assert_allclose(np.asarray(rescale(x, *limits)), [0, 0.5, 1])

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("exclude_dims", [None, 0])
    def test_one_bad_pixel_changes_no_other(self, bad, exclude_dims, backend):
        clean = _image(np.uint8).astype(np.float32)
        clean[1, 5, 5] = 100
        dirty = clean.copy()
        dirty[1, 5, 5] = bad
        others = np.isfinite(dirty)
        out = np.asarray(rescale(BACKENDS[backend](dirty), exclude_dims=exclude_dims))
        np.testing.assert_array_equal(out[others], np.asarray(rescale(clean, exclude_dims=exclude_dims))[others])
        np.testing.assert_equal(out[1, 5, 5], np.float32(bad))

    @pytest.mark.parametrize("bad, end", [(np.nan, 0), (np.inf, 1), (-np.inf, 0)])
    def test_bad_pixel_in_bit_conversions(self, bad, end, backend):
        x = BACKENDS[backend](np.array([0, 1, 2, bad, 4], np.float32))
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # casting NaN to an integer is undefined
            np.testing.assert_array_equal(to_8_bit(x), [0, 63, 127, 255 * end, 255])
            np.testing.assert_array_equal(to_16_bit(x), [0, 16383, 32767, 65535 * end, 65535])

    def test_nothing_to_rescale(self, backend):
        for image in (np.full((4, 5), 7, np.uint8), np.full((4, 5), np.nan, np.float32), np.arange(4.)):
            exclude_dims = 0 if image.ndim == 1 else None       # one value for each limit
            out = np.asarray(rescale(BACKENDS[backend](image), exclude_dims=exclude_dims))
            np.testing.assert_array_equal(out, np.zeros(image.shape))


def test_dask_stays_lazy():
    def refuse(block):
        raise AssertionError("computed")
    x = da.from_array(np.zeros((8, 8), np.float32), chunks=4).map_blocks(refuse, meta=np.empty((0, 0), np.float32))
    assert isinstance(rescale(x), da.Array) and isinstance(rescale(x, exclude_dims=0), da.Array)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint8, np.bool_, np.float16])
def test_rescale_on_mps(dtype):
    image = _image(dtype)
    out = rescale(torch.tensor(image, device="mps"), exclude_dims=0).cpu().numpy()
    np.testing.assert_allclose(out, _reference(image, axis=(1, 2)), atol=1e-6)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint16, np.bool_, np.float16])
class TestFilters:
    def test_correct_illumination(self, dtype):
        rng = np.random.default_rng(1)
        image = rng.integers(0, 2 if dtype is np.bool_ else 60, (60, 60)).astype(dtype)
        image[20:40, 20:40] = 1 if dtype is np.bool_ else 120
        as_float = image.astype(np.float64)
        blurred = gaussian_filter(as_float, 5)
        out = correct_illumination(image)
        np.testing.assert_allclose(out, (as_float - blurred) / blurred.std(), atol=2e-4)
        assert out.min() < 0 < out.max()

    def test_moving_average(self, dtype):
        x = _image(dtype, (30, 2))
        expected = convolve1d(x.astype(np.float64), np.ones(4) / 4, axis=0)
        np.testing.assert_allclose(moving_average(x, 4), expected, rtol=1e-5, atol=1e-5 * np.abs(expected).max())


def test_moving_average_of_a_list():
    np.testing.assert_allclose(moving_average([0, 1, 0, 1, 0, 1], 2), moving_average([0., 1, 0, 1, 0, 1], 2))


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.int16])
def test_quantile_rescale(dtype):
    x = _image(dtype, (40, 40))
    out = quantile_rescale(x, 0.1, 0.9)
    np.testing.assert_allclose(out, quantile_rescale(x.astype(np.float64), 0.1, 0.9), atol=1e-6)
    assert out[x == x.min()].max() == 0


def test_is_same_dtype():
    names = ["bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
             "float16", "float32", "float64", "complex64", "complex128"]
    forms = [(name, form) for name in names for form in (np.dtype(name), np.dtype(name).type, getattr(torch, name, None))
             if form is not None]
    for (name1, form1), (name2, form2) in itertools.product(forms, repeat=2):
        assert is_same_dtype(form1, form2) is (name1 == name2), (form1, form2)
    assert is_same_dtype(torch.bfloat16, torch.bfloat16)
    assert not any(is_same_dtype(torch.bfloat16, form) or is_same_dtype(form, torch.bfloat16) for _, form in forms)
    for unknown in (None, "no such type"):
        assert not is_same_dtype(unknown, unknown)
        assert not any(is_same_dtype(unknown, form) or is_same_dtype(form, unknown) for _, form in forms)
