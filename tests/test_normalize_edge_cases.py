"""Normalization of ordinary images that used to come out blank or raise: other axes, integer
tensors, padding, hot pixels, a high background, and default arguments."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from ocdkit.array import (
    gamma_normalize, localnormalize, normalize99, normalize99_hist, normalize_image, qnorm,
)

BACKENDS = {"numpy": np.asarray, "torch": torch.tensor}


def _reference(image, lower=0.01, upper=99.99, dim=None):
    image = image.astype(np.float64)
    axis = None if dim is None else tuple(i for i in range(image.ndim) if i != dim % image.ndim)
    low, high = np.quantile(image, [lower / 100, upper / 100], axis=axis, keepdims=True)
    return np.clip((image - low) / (high - low), 0, 1)


def _padded(background=0, seed=0):
    """A stitched image: texture in the middle of a constant border."""
    image = np.full((400, 400), background, np.uint16)
    image[150:250, 150:250] = np.random.default_rng(seed).integers(100, 1000, (100, 100))
    return image


def _hot_pixels(count, seed=0):
    rng = np.random.default_rng(seed)
    image = rng.integers(100, 200, (256, 256)).astype(np.uint16)
    image.flat[rng.choice(image.size, count, replace=False)] = np.linspace(65535, 1000, count)
    return image


def _high_background(seed=0):
    return np.random.default_rng(seed).normal(20000, 500, (200, 200)).astype(np.uint16)


HARD_IMAGES = {
    "zero padding": _padded(), "gray padding": _padded(500), "bright padding": _padded(1000),
    "hot pixel": _hot_pixels(1), "hot pixels": _hot_pixels(6), "high background": _high_background(),
}


@pytest.mark.parametrize("backend", BACKENDS)
class TestNormalize99:
    @pytest.mark.parametrize("shape", [(7, 50), (3, 3, 50), (3, 4, 30), (3, 4, 20, 20), (2, 3, 4, 5, 6)])
    def test_every_dim(self, shape, backend):
        rng = np.random.default_rng(0)
        for dtype in (np.float32, np.float64):
            image = rng.random(shape) * np.array([1, 10, 100])[rng.integers(0, 3, (*shape[:-1], 1))]
            image = image.astype(dtype)
            for dim in [None, *range(-len(shape), len(shape))]:
                out = np.asarray(normalize99(BACKENDS[backend](image), lower=2, upper=95, dim=dim))
                np.testing.assert_allclose(out, _reference(image, 2, 95, dim), atol=2e-6)

    @pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "uint16", "int16", "int32", "int64", "float16"])
    def test_every_type(self, dtype, backend):
        rng = np.random.default_rng(1)
        low, high = (0, 2) if dtype == "bool" else (0, 256) if dtype == "uint8" else (-128, 128) if dtype == "int8" else (0, 65000)
        image = rng.integers(low, high, (3, 40, 41)).astype(dtype)
        for dim in (None, 0, 2):
            out = np.asarray(normalize99(BACKENDS[backend](image), lower=1, upper=99, dim=dim))
            assert out.dtype == np.float32
            np.testing.assert_allclose(out, _reference(image, 1, 99, dim), atol=2e-6)

    @pytest.mark.parametrize("limits", [(20, 200), (20.0, 200.0), (np.float64(20), np.float64(200))])
    def test_contrast_limits(self, limits, backend):
        image = np.arange(256, dtype=np.uint8)
        out = np.asarray(normalize99(BACKENDS[backend](image), contrast_limits=limits))
        np.testing.assert_allclose(out, np.clip((np.arange(256.) - 20) / 180, 0, 1), atol=1e-6)


def test_half_precision_tensors():
    image = torch.linspace(-60000, 60000, 1000)
    for dtype in (torch.float16, torch.bfloat16):
        x = image.to(dtype)
        torch.testing.assert_close(normalize99(x), normalize99(x.float()))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU")
def test_mps():
    image = np.random.default_rng(2).integers(0, 65000, (3, 4, 50)).astype(np.int32)
    for dim in (None, 0, 1, -1):
        out = normalize99(torch.tensor(image, device="mps"), lower=1, upper=99, dim=dim).cpu().numpy()
        np.testing.assert_allclose(out, _reference(image, 1, 99, dim), atol=2e-6)
    limits = np.float64(100), np.float64(60000)
    out = normalize99(torch.tensor(image, device="mps"), contrast_limits=limits).cpu().numpy()
    np.testing.assert_allclose(out, np.clip((image - 100) / 59900, 0, 1), atol=1e-6)


@pytest.mark.parametrize("backend", BACKENDS)
def test_hist_is_exact(backend):
    for image in HARD_IMAGES.values():
        out = np.asarray(normalize99_hist(BACKENDS[backend](image)))
        np.testing.assert_allclose(out, _reference(image), atol=1e-5)
        assert np.unique(out).size > 50


def _middle(image, size):
    return image[tuple(slice((n - size) // 2, (n + size) // 2) for n in image.shape)]


@pytest.mark.parametrize("name", HARD_IMAGES)
class TestLocalnormalize:
    def test_texture_is_kept(self, name):
        image = HARD_IMAGES[name]
        out = localnormalize(image)
        assert out.dtype == np.float32 and np.isfinite(out).all()
        assert np.unique(_middle(out, 60)).size > 100 and _middle(out, 60).std() > 0.05
        if "padding" in name:                       # flat where neither blur reaches the texture
            assert np.ptp(out[:20]) == 0

    def test_torch_agrees(self, name):
        pytest.importorskip("torchvision")
        image = _middle(HARD_IMAGES[name], 160).astype(np.float32)
        expected = localnormalize(image)
        # 2D, one channel, several channels, and a batch
        for shape in ((), (1,), (3,), (2, 3)):
            x = torch.tensor(np.broadcast_to(image, (*shape, *image.shape)).copy())
            out = localnormalize(x)
            assert out.shape == x.shape
            for plane in out.reshape(-1, *image.shape).numpy():
                # the two libraries cut the Gaussian at 3 and at 4 sigma
                np.testing.assert_allclose(plane, expected, atol=0.06)


@pytest.mark.skipif(sys.platform == "win32", reason="no resource module")
def test_localnormalize_tensor_memory():
    # a full 121 x 121 kernel takes 1 GB for this image on the CPU
    pytest.importorskip("torchvision")
    code = ("import resource, torch; from ocdkit.array import localnormalize; localnormalize(torch.rand(1, 64, 64)); "
            "peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; before = peak(); "
            "localnormalize(torch.rand(1, 128, 128)); print(peak() - before)")
    grown = int(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)
    assert grown / (1024 if sys.platform == "darwin" else 1) < 300_000      # in kB


class TestQnorm:
    @pytest.mark.parametrize("name", HARD_IMAGES)
    def test_not_blank(self, name):
        image = HARD_IMAGES[name]
        out = qnorm(image)
        assert out.dtype == np.float32 and out.shape == image.shape
        assert out.min() == 0 and out.max() == 1 and np.unique(out).size > 50
        assert np.mean((out > 0) & (out < 1)) > 0.03

    @pytest.mark.parametrize("count", [1, 2, 4, 6])
    def test_hot_pixels_do_not_matter(self, count):
        rng = np.random.default_rng(8)
        image = (100 + rng.gamma(2, 40, (256, 256))).astype(np.uint16)
        hot = image.copy()
        where = rng.choice(image.size, count, replace=False)
        hot.flat[where] = rng.integers(5000, 65535, count)
        difference = np.abs(qnorm(hot) - qnorm(image))
        difference.flat[where] = 0
        assert difference.max() < 0.05

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.int16, np.float32])
    def test_linear_between_the_limits(self, dtype):
        rng = np.random.default_rng(3)
        image = np.clip(20 + rng.gamma(2, 20, (128, 128)), 0, 255).astype(dtype)
        out, *_, low, high = qnorm(image, debug=True)
        assert low < high and out.dtype == np.float32
        if not np.issubdtype(dtype, np.unsignedinteger):    # limits on the 16-bit scale it is binned on
            low, high = (image.min() + v / 65535 * np.ptp(image) for v in (low, high))
        expected = np.clip((image.astype(np.float64) - low) / (high - low), 0, 1)
        np.testing.assert_allclose(out, expected, atol=1e-4)

    def test_offset_does_not_matter(self):
        image = (100 + np.random.default_rng(4).gamma(2, 40, (200, 200))).astype(np.uint16)
        np.testing.assert_allclose(qnorm(image + 20000), qnorm(image), atol=1e-5)

    @pytest.mark.parametrize("shape", [(120, 90), (3, 120, 90), (2, 3, 60, 90)])
    @pytest.mark.parametrize("dtype", [np.uint16, np.float32])
    def test_dx_only_thins_the_histogram(self, shape, dtype):
        image = (100 + np.random.default_rng(5).gamma(2, 40, shape)).astype(dtype)
        full, thinned = qnorm(image), qnorm(image, dx=2)
        assert thinned.shape == shape
        # the same picture with somewhat different limits
        assert np.corrcoef(full.ravel(), thinned.ravel())[0, 1] > 0.95

    def test_few_gray_values(self):
        # no density to fit: a constant image, two or three levels, and a histogram that is a line
        rng = np.random.default_rng(6)
        assert not qnorm(np.full((40, 40), 7, np.uint16)).any()
        for levels in (2, 3):
            image = rng.integers(0, levels, (40, 40)).astype(np.uint8)
            np.testing.assert_allclose(qnorm(image), image / (levels - 1), atol=1e-6)
        flat = np.tile(np.arange(201, dtype=np.uint16), (50, 1))
        np.testing.assert_allclose(qnorm(flat), flat / 200, atol=1e-6)
        rising = np.repeat(np.arange(201), 10 * np.arange(1, 202)).astype(np.uint16)
        np.testing.assert_allclose(qnorm(rising), rising / 200, atol=1e-2)
        assert qnorm(rising, debug=True)[0].shape == rising.shape


class TestGammaNormalize:
    def _case(self, shape, channel_axis):
        """An image, a mask of its spatial axes, and the expected result for a target of 0.5."""
        rng = np.random.default_rng(7)
        image = (rng.random((*shape, 3)) ** [0.5, 1, 2]).astype(np.float32) + 0.1
        mask = rng.random(shape) > 0.6
        scaled = (image - image.min()) / np.ptp(image)
        expected = scaled ** (np.log(0.5) / np.log(scaled[mask].mean(0)))
        return np.moveaxis(image, -1, channel_axis), mask, np.moveaxis(expected, -1, channel_axis)

    @pytest.mark.parametrize("shape", [(30, 40), (6, 30, 40)])
    @pytest.mark.parametrize("channel_axis", [-1, 0, 1])
    def test_channels(self, shape, channel_axis):
        image, mask, expected = self._case(shape, channel_axis)
        for target in (0.5, np.float32(0.5), torch.tensor(0.5), [0.5, 0.5, 0.5]):
            out = gamma_normalize(image, mask, target=target, channel_axis=channel_axis)
            np.testing.assert_allclose(out, expected, atol=1e-4)
        out = normalize_image(image, mask, foreground=True, iterations=0, channel_axis=channel_axis)
        np.testing.assert_allclose(out, expected, atol=1e-4)

    @pytest.mark.parametrize("shape", [(30, 40), (30, 40, 3)])
    @pytest.mark.parametrize("dtype", [np.float32, np.uint16, np.int16])
    def test_default_arguments(self, shape, dtype):
        image, mask, _ = self._case((30, 40), -1)
        image = (image * 1000).astype(dtype)[(...,) if len(shape) == 3 else (..., 0)]
        out = gamma_normalize(image, mask)
        assert out.shape == shape and np.isfinite(out).all()
        # the geometric mean lands near the target, and the image is not blank
        assert 0.3 < out[mask].mean() < 0.6 and out.std() > 0.1
        np.testing.assert_allclose(out, normalize_image(image, mask, foreground=True, iterations=0, channel_axis=-1), atol=1e-4)

    def test_mask_with_a_channel_axis(self):
        image, mask, expected = self._case((30, 40), 0)
        out = gamma_normalize(image, np.stack([mask] * 3), channel_axis=0)
        np.testing.assert_allclose(out, expected, atol=1e-4)
