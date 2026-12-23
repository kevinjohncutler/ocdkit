"""What ``image_grid`` shows for each kind of array.

Every check decodes the tiles from the figure itself, so it covers the whole way from the array
to the bytes the browser gets.
"""

from __future__ import annotations

import base64
import re
import time
import urllib.request

import imagecodecs
import numpy as np
import pytest

from ocdkit.io.figure_server import ArraySource
from ocdkit.plot import image_grid
from ocdkit.plot.image_grid import _fit_uint16
from ocdkit.plot.svg import _linear_p3_to_uint8_srgb_peaknorm, uhdr_data_url

RAMP = np.tile(np.linspace(0, 1, 128), (32, 1))     # black on the left, white on the right
RGB = np.stack([RAMP, RAMP[:, ::-1], RAMP * 0.5], axis=-1)


def _tiles(items, **kwargs):
    """Each tile of the grid as ``(file bytes, decoded pixels)``."""
    svg = image_grid(items, **kwargs).to_string()
    out = []
    for kind, data in re.findall(r'<image [^>]*?href="data:image/(\w+);base64,([^"]+)"', svg):
        raw = base64.b64decode(data)
        decode = imagecodecs.png_decode if kind == "png" else imagecodecs.jpeg_decode
        out.append((raw, decode(raw)))
    return out


def _gray(tile):
    """A tile as one channel, after checking that it has no color of its own."""
    px = tile.reshape(tile.shape[0], tile.shape[1], -1)
    assert px.shape[2] in (1, 3)
    assert (px == px[..., :1]).all()
    return px[..., 0]


# ── the display range ─────────────────────────────────────────────────

@pytest.mark.parametrize("img", [
    pytest.param((RAMP * 2021 + 101).astype(np.uint16), id="12-bit camera frame"),
    pytest.param((RAMP * 65535).astype(np.uint16), id="uint16"),
    pytest.param((RAMP * 65535).astype(np.uint16)[..., None], id="uint16 with one channel"),
    pytest.param((RAMP * 4000 - 100).astype(np.int16), id="int16"),
    pytest.param((RAMP * 1e6).astype(np.int64), id="int64"),
    pytest.param((RAMP * 4000 + 200).astype(np.float32), id="raw float32"),
    pytest.param(RAMP * 10 - 3, id="float64 with negative values"),
    pytest.param((RAMP * 100).astype(np.float16), id="float16"),
])
def test_images_outside_the_display_range_span_black_to_white(img):
    (_, tile), = _tiles([img])
    row = _gray(tile)[0].astype(int)
    assert (row[0], row[-1]) == (0, 255)
    np.testing.assert_allclose(row, np.linspace(0, 255, 128), atol=1.5)


def test_pixels_without_a_value_do_not_blank_the_tile():
    img = (RAMP * 4000 + 200).astype(np.float32)
    clean, = _tiles([img])
    img[3, 5], img[4, 6], img[5, 7] = np.nan, np.inf, -np.inf
    (_, tile), = _tiles([img])
    got, want = _gray(tile), _gray(clean[1]).copy()
    want[3, 5], want[4, 6], want[5, 7] = 0, 255, 0
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("img", [RAMP, RGB, RGB * 4], ids=["gray", "color", "HDR color"])
def test_a_missing_value_leaves_the_rest_of_a_float_image_alone(img, recwarn):
    img = img.astype(np.float32)
    clean, = _tiles([img])
    img[3, 100] = np.nan
    (_, tile), = _tiles([img])
    # (the JPEG of an HDR tile spreads the black pixel over its block, and rounds elsewhere)
    np.testing.assert_allclose(tile[16:], clean[1][16:], atol=3)
    assert tile[3, 100].max() < 128 < clean[1][3, 100].max()
    assert not [w for w in recwarn if "cast" in str(w.message)]


def test_an_image_without_any_value_is_black():
    (_, tile), = _tiles([np.full((8, 8), np.nan)])
    assert not tile.any()


def test_integer_color_images_share_one_range():
    img = np.stack([RAMP * 4000, RAMP * 2000, np.full_like(RAMP, 1000)], -1).astype(np.uint16)
    (_, tile), = _tiles([img])
    np.testing.assert_allclose(tile[0, -1], [255, 127.5, 63.75], atol=1)
    np.testing.assert_allclose(tile[0, 0], [0, 0, 63.75], atol=1)


def test_integer_color_images_with_the_matplotlib_backend():
    img = (np.stack([RAMP] * 3, axis=-1) * 4000).astype(np.uint16)
    fig, _, _ = image_grid([img], backend="matplotlib", return_axes=True)
    shown = fig.axes[0].images[0].get_array()
    np.testing.assert_allclose(shown[0, :, 0], np.linspace(0, 255, 128), atol=1.5)


def _png(pixels):
    return imagecodecs.png_encode(np.ascontiguousarray(pixels))


def _encoded(linear):
    """Linear light as 8-bit sRGB values."""
    x = linear.astype(np.float32)
    y = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return (y * 255).astype(np.uint8)


U8 = (RAMP * 200).astype(np.uint8)
FLAT = np.where(RAMP > 0.5, 0.8, 0.2)                # two gray levels: a label map, not light


@pytest.mark.parametrize("img, want", [
    pytest.param(U8, U8, id="uint8 gray"),
    pytest.param(U8[..., None], U8, id="uint8 with one channel"),
    pytest.param((RGB * 200).astype(np.uint8), (RGB * 200).astype(np.uint8), id="uint8 color"),
    pytest.param(np.dstack([(RGB * 200).astype(np.uint8), np.full(RAMP.shape, 255, np.uint8)]),
                 (RGB * 200).astype(np.uint8), id="uint8 color with an opaque alpha"),
    pytest.param(RAMP > 0.5, (RAMP > 0.5) * np.uint8(255), id="bool"),
    pytest.param((RAMP > 0.5).astype(int), (RAMP > 0.5) * np.uint8(255), id="int 0 and 1"),
    pytest.param(np.ones((8, 8), int), np.full((8, 8), 255, np.uint8), id="int, all 1"),
    pytest.param(RAMP, _encoded(RAMP), id="float gray"),
    pytest.param(RAMP * 0.4 + 0.1, _encoded(RAMP * 0.4 + 0.1), id="float gray, part of the range"),
    pytest.param(RGB, _encoded(RGB), id="float color"),
    pytest.param(FLAT, (FLAT * 255).astype(np.uint8), id="float with few colors"),
])
def test_images_inside_the_display_range_are_not_touched(img, want):
    (raw, _), = _tiles([img])
    assert raw == _png(want)


def test_float_color_above_one_stays_linear_light():
    """Color floats above 1 are how a picture asks for more than paper white (an Ultra HDR JPEG)."""
    img = (RGB * 4).astype(np.float32)
    (raw, _), = _tiles([img])
    want = uhdr_data_url(img, _linear_p3_to_uint8_srgb_peaknorm(img), sdr_white_nits=1600.0)
    assert raw == base64.b64decode(want.split(",", 1)[1])


def test_gray_float_encodes_without_the_nearest_neighbor_path():
    (_, tile), = _tiles([RAMP.astype(np.float32)], hdr_nearest=False)
    assert tile.shape == RAMP.shape + (3,)
    assert tile[0, 0].max() < 10 and tile[0, -1].min() > 245


@pytest.mark.parametrize("key, extra", [
    ("image", {"labels": np.ones(RAMP.shape, np.uint8)}),
    ("base", {"overlay": np.zeros(RAMP.shape + (4,), np.uint8)}),
], ids=["under labels", "under an overlay"])
@pytest.mark.parametrize("img", [
    (RAMP * 2021 + 101).astype(np.uint16),
    np.stack([(RAMP * 2021 + 101).astype(np.uint16)] * 3, axis=-1),
    (RAMP * 4000 + 200).astype(np.float32),
    RAMP > 0.1,
], ids=["uint16", "uint16 color", "raw float", "bool"])
def test_the_image_under_another_layer_is_scaled_too(key, extra, img):
    (_, tile), = _tiles([{key: img, **extra}])
    row = _gray(tile)[0].astype(int)
    assert (row[0], row[-1]) == (0, 255)


# ── transparency ──────────────────────────────────────────────────────

def _see_through(dtype=np.uint8):
    a = np.dstack([RGB, RAMP])
    return (a * 255).astype(np.uint8) if dtype == np.uint8 else a.astype(dtype)


def test_transparency_is_kept():
    img = _see_through()
    (_, tile), = _tiles([img])
    np.testing.assert_array_equal(tile, img)
    full = imagecodecs.png_decode(ArraySource(img, fmt="png").get_bytes())
    np.testing.assert_array_equal(full, img)


def test_alpha_is_coverage_and_not_light():
    """Color is gamma-encoded for the browser, alpha is not."""
    img = _see_through(np.float32)
    (_, tile), = _tiles([img])
    np.testing.assert_array_equal(tile[..., :3], _encoded(RGB))
    np.testing.assert_array_equal(tile[..., 3], (img[..., 3] * 255).astype(np.uint8))


@pytest.mark.parametrize("dtype, full", [(np.uint16, 65535), (np.uint16, 255), (np.int64, 255), (np.int32, 1)])
def test_alpha_of_integer_color_images(dtype, full):
    color = (RGB * 4000).astype(dtype)
    clear = np.dstack([color, np.where(RAMP > 0.5, full, 0)]).astype(dtype)
    (_, tile), = _tiles([clear])
    np.testing.assert_array_equal(tile[..., 3], np.where(RAMP > 0.5, 255, 0))
    (_, plain), = _tiles([color])
    np.testing.assert_array_equal(tile[..., :3], plain)


def test_a_shrunken_tile_has_no_dark_rim():
    """Averaging pixels must not mix in the (usually black) color of a transparent one."""
    img = np.zeros((1024, 1024, 4), np.uint8)
    img[:, 511:] = 200, 100, 50, 255
    (_, tile), = _tiles([img], target_tile_px=512)
    assert tile.shape == (512, 512, 4)
    np.testing.assert_array_equal(tile[0, 255], [200, 100, 50, 127])


@pytest.mark.parametrize("fontcolor", ["auto", "auto-cell"])
def test_text_over_transparent_pixels_takes_the_color_of_the_page(fontcolor):
    clear = np.zeros((64, 64, 4), np.uint8)
    solid = np.dstack([np.zeros((64, 64, 3), np.uint8), np.full((64, 64), 255, np.uint8)])
    solid[-1, -1, 3] = 0
    picks = [set(re.findall(r"--ocd-tt-\w+:([^;\"]+)", image_grid(
        [img], plot_labels=["flow"], fontcolor=fontcolor).to_string())) for img in (clear, solid)]
    assert picks == [{"currentColor"}, {"#ffffff"}]


# ── label ids that do not fit in 16 bits ──────────────────────────────

def _label_tile(mask, **options):
    """The label matrix and the palette of a live label tile, as the page receives them."""
    svg = image_grid([{"labels": mask, **options}]).to_string()
    tag = re.search(r"<canvas [^>]*data-label-tile[^>]*>", svg).group(0)
    attrs = dict(re.findall(r'data-([\w-]+)="([^"]*)"', tag))
    if "labels" in attrs:
        raw = base64.b64decode(attrs["labels"])
    else:                                              # a large mask is fetched
        for _ in range(100):
            with urllib.request.urlopen(attrs["labels-src"], timeout=5) as r:
                raw = r.read()
            if raw:
                break
            time.sleep(0.05)
    palette = attrs["palette"]
    if palette != "sinebow":
        palette = np.frombuffer(base64.b64decode(palette), np.uint8).reshape(-1, 4)
    return np.frombuffer(raw, "<u2").reshape(mask.shape), palette


BIG_IDS = np.array([0, 1, 65535, 65536, 65537, 131072, 5_000_000_000])


def _big_id_mask(size):
    return BIG_IDS[np.arange(size * size).reshape(size, size) // 3 % len(BIG_IDS)]


@pytest.mark.parametrize("size", [32, 720], ids=["inline", "fetched"])
def test_large_label_ids_stay_different_cells(size):
    mask = _big_id_mask(size)
    shown, _ = _label_tile(mask, palette="raw")
    assert (shown[mask == 0] == 0).all()
    pairs = np.unique(np.stack([mask.ravel(), shown.ravel()]), axis=1).T
    assert len(pairs) == len(np.unique(shown)) == len(BIG_IDS)


@pytest.mark.parametrize("n_colors", [5, 200_000], ids=["a cycle of colors", "one color for each id"])
@pytest.mark.parametrize("size", [32, 720], ids=["inline", "fetched"])
def test_large_label_ids_keep_the_color_of_their_id(size, n_colors):
    mask = _big_id_mask(size) % 1_000_000
    palette = np.random.default_rng(0).integers(0, 256, (n_colors, 4), np.uint8)
    shown, sent = _label_tile(mask, palette=palette)
    cells = mask > 0
    # The page looks a cell up at ``id % number of colors``.
    np.testing.assert_array_equal(sent[shown[cells] % len(sent)], palette[mask[cells] % n_colors])
    assert len(np.unique(shown)) == len(np.unique(mask))
    assert len(sent) <= len(BIG_IDS) or len(sent) == n_colors


def test_no_cell_is_lost_when_there_are_more_than_16_bits_of_them():
    mask = np.arange(300 * 300).reshape(300, 300)
    shown, _ = _label_tile(mask, palette="raw")
    np.testing.assert_array_equal(shown == 0, mask == 0)
    shown, sent = _label_tile(mask, palette=np.arange(28, dtype=np.uint8).reshape(7, 4))
    np.testing.assert_array_equal(shown == 0, mask == 0)
    np.testing.assert_array_equal(sent[shown % len(sent)][mask > 0, 0] // 4, mask[mask > 0] % 7)


def test_many_cells_keep_their_colors_when_each_has_its_own():
    """40,000 cells with ids above 65535 leave no room for a second id of any color."""
    mask = np.arange(200 * 200).reshape(200, 200) + 100_000
    palette = np.random.default_rng(0).integers(0, 256, (140_000, 4), np.uint8)
    shown, sent = _fit_uint16(mask, palette)
    assert shown.min() > 0 and len(np.unique(shown)) == mask.size
    np.testing.assert_array_equal(sent[shown.astype(int) % len(sent)], palette[mask])
    # More colors than 16 bits can name: some cells share one, and none is lost.
    mask = np.arange(300 * 300).reshape(300, 300) + 100_000
    shown, sent = _fit_uint16(mask, np.zeros((200_000, 4), np.uint8))
    assert shown.min() > 0 and len(sent) == 65535
