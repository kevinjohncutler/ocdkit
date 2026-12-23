"""Coarser levels of the images that the tile server shows."""
import numpy as np
import pytest

from ocdkit.tileserve._pyramid import image_pyramid, pyramid_dims

SIZES = [*range(1, 71), 1023, 1039, 2047]


@pytest.mark.parametrize("mode", ["mean", "nearest"])
def test_level_sizes_are_the_declared_ones(mode):
    for n in SIZES:
        for shape in ((n, 64), (37, n), (n, n // 3 + 1, 4)):
            levels = image_pyramid(np.zeros(shape, np.uint8), 5, mode)
            assert [(h, w) for h, w, _ in levels] == pyramid_dims(*shape[:2], 5)
            assert all(a.shape == (h, w, *shape[2:]) and a.dtype == np.uint8 for h, w, a in levels)


@pytest.mark.parametrize("shape", [(1024, 1024), (1039, 1023), (512, 600, 3)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_levels_are_as_bright_as_the_image(shape, dtype):
    image = np.random.default_rng(0).integers(0, 202, shape).astype(dtype)
    # A level pixel of an image of odd size covers more than four pixels of the finer
    # level, so the mean moves only by rounding.
    for _, _, level in image_pyramid(image):
        assert level.dtype == dtype
        assert level.mean(dtype=float) == pytest.approx(image.mean(dtype=float), abs=0.05)


def test_even_sizes_average_two_by_two():
    image = np.random.default_rng(0).random((256, 192), np.float32)
    for (_, _, level), (_, _, finer) in zip(image_pyramid(image), image_pyramid(image)[1:]):
        h, w = level.shape
        np.testing.assert_allclose(level, finer.reshape(h, 2, w, 2).mean(axis=(1, 3)), rtol=1e-6)


@pytest.mark.parametrize("n", [95, 1023, 1039])
def test_level_pixels_cover_the_whole_image_evenly(n):
    position = np.broadcast_to(np.arange(n, dtype=np.float64) + 0.5, (32, n))
    for image, axis in ((position, 1), (position.T, 0)):
        for h, w, level in image_pyramid(image):
            m = level.shape[axis]
            # less than half a pixel off, because two parts share the pixel between them
            np.testing.assert_allclose(np.take(level, 0, 1 - axis), (np.arange(m) + 0.5) * n / m,
                                       rtol=0, atol=0.5)


@pytest.mark.parametrize("n", [95, 1023, 1039])
def test_band_at_the_far_edge_is_on_every_level(n):
    image = np.zeros((n, n), np.float32)
    image[:, -8:] = image[-8:] = 1
    for h, w, level in image_pyramid(image):
        assert level[0, -1] == pytest.approx(min(1, 8 * w / n))
        assert level[-1, 0] == pytest.approx(min(1, 8 * h / n))


@pytest.mark.parametrize("n", [64, 67])
def test_missing_values_are_left_out(n):
    image = np.full((n, n), 3.0, np.float32)
    image[20, 30] = np.nan
    for _, _, level in image_pyramid(image)[:-1]:
        np.testing.assert_allclose(level, 3, rtol=1e-6)
    image[:32, :32] = np.nan
    coarsest = image_pyramid(image)[0][2]
    assert np.isnan(coarsest[0, 0]) and coarsest[-1, -1] == pytest.approx(3)
    # every value that is there counts the same
    corner = np.array([[np.nan, 1], [5, 3]], np.float32)
    assert image_pyramid(corner)[0][2] == 3


@pytest.mark.parametrize("n", [64, 95, 1039])
def test_labels_are_sampled_evenly_and_never_blended(n):
    labels = np.arange(n * n, dtype=np.int32).reshape(n, n)
    for h, w, level in image_pyramid(labels, mode="nearest"):
        rows, cols = np.divmod(level, n)
        assert (rows == rows[:, :1]).all() and (cols == cols[:1]).all()
        assert np.abs(rows[:, 0] + 0.5 - (np.arange(h) + 0.5) * n / h).max() <= 0.5
        assert np.abs(cols[0] + 0.5 - (np.arange(w) + 0.5) * n / w).max() <= 0.5
