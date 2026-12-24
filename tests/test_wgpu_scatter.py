"""Scatter plots on the GPU: point counts, ranges, colors, and large inputs.

``np.histogram2d`` is the reference for which points land where. The GPU works
in float32, so a point that lies on a bin edge may fall into the neighbor bin.
"""
import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

from ocdkit.wgpu import (  # noqa: E402
    aggregators,
    core,
    get_device,
    rasterize_points,
    render_scatter_by,
    render_scatter_gpu,
    render_scatter_value,
    wgpu_scatter,
)


@pytest.fixture(autouse=True, scope="module")
def _adapter():
    try:
        get_device()
    except Exception:
        pytest.skip("no wgpu adapter available")


def _histogram(x, y, width, height, x_range=None, y_range=None):
    limits = None if x_range is None else (y_range, x_range)
    return np.histogram2d(y, x, bins=(height, width), range=limits)[0]


def _render_all(x, y, **kwargs):
    """The same points through each of the three public renderers."""
    ones = np.ones(len(x))
    return {
        "count": render_scatter_gpu(x, y, **kwargs),
        "by": render_scatter_by(x, y, ones.astype(int) - 1, color_key=["red"], **kwargs),
        "max": render_scatter_value(x, y, ones, op="max", **kwargs),
        "mean": render_scatter_value(x, y, ones, op="mean", **kwargs),
    }


# ---------------------------------------------------------------------------
# Which points are drawn, and where
# ---------------------------------------------------------------------------

def test_automatic_range_counts_every_point():
    x, y = np.random.default_rng(0).normal(size=(2, 1000))
    counts = rasterize_points(x, y, plot_width=50, plot_height=40)
    assert counts.sum() == 1000
    assert np.abs(counts - _histogram(x, y, 50, 40)).max() <= 1


def test_explicit_range_drops_only_points_outside():
    x, y = np.random.default_rng(1).random((2, 1000))
    # Both edges, just beyond the upper one, and beyond what float32 can hold.
    x[:4] = [0.2, 0.8, 0.8 + 1e-12, 1e300]
    y[:4] = 0.5
    kwargs = dict(x_range=(0.2, 0.8), y_range=(0.0, 1.0))
    counts = rasterize_points(x, y, plot_width=30, plot_height=20, **kwargs)
    expected = _histogram(x, y, 30, 20, **kwargs)
    assert counts.sum() == expected.sum()
    assert np.abs(counts - expected).max() <= 1


def test_reversed_range_mirrors_the_plot():
    x, y = np.random.default_rng(2).random((2, 1000)) * 0.9 + 0.05
    kwargs = dict(plot_width=32, plot_height=16, y_range=(0, 1))
    forward = rasterize_points(x, y, x_range=(0, 1), **kwargs)
    backward = rasterize_points(x, y, x_range=(1, 0), **kwargs)
    assert backward.sum() == 1000
    assert np.abs(backward[:, ::-1] - forward).max() <= 1


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_points_are_ignored(bad):
    x, y = np.random.default_rng(3).normal(size=(2, 1000))
    clean_x, clean_y = x[2:].copy(), y[2:].copy()
    x[0], y[1] = bad, bad
    x[1] = 1e6   # dropped with its y, so it must not stretch the range either
    counts = rasterize_points(x, y, plot_width=50, plot_height=40)
    np.testing.assert_array_equal(
        counts, rasterize_points(clean_x, clean_y, plot_width=50, plot_height=40))
    assert counts.sum() == 998
    for name, image in _render_all(x, y, plot_width=50, plot_height=40).items():
        clean = _render_all(clean_x, clean_y, plot_width=50, plot_height=40)[name]
        np.testing.assert_array_equal(image, clean, err_msg=name)


def test_categories_and_values_stay_with_their_points():
    x = np.array([np.nan, 0.1, 5.0, 0.9])
    y = np.array([0.5, 0.5, 0.5, 0.5])
    kwargs = dict(plot_width=2, plot_height=1, x_range=(0, 1), y_range=(0, 1))
    by = render_scatter_by(x, y, [0, 0, 0, 1], color_key=["red", "blue"], **kwargs)
    assert by[0, 0, :3].tolist() == [255, 0, 0]
    assert by[0, 1, :3].tolist() == [0, 0, 255]
    for op in ("max", "sum", "mean"):
        value = render_scatter_value(x, y, [9.0, 1.0, 9.0, 3.0], op=op,
                                     cmap_name="gray", vmin=0, vmax=3, **kwargs)
        assert value[0, :, 0].tolist() == [85, 255], op


@pytest.mark.parametrize("error", [0.9999995, 1.0000005])
def test_colors_do_not_depend_on_the_last_digits_of_an_adapter(monkeypatch, error):
    # WGSL allows errors of a few units in the last place in a division, and adapters
    # differ in it. The shaders with such errors stand for the other adapters.
    x = np.repeat(np.arange(6) + 0.5, np.arange(6) + 1)
    y = np.full(x.size, 0.5)
    kwargs = dict(plot_width=6, plot_height=1, x_range=(0, 6), y_range=(0, 1), vmin=0)

    def draw():
        return {"count": render_scatter_gpu(x, y, transfer="linear", **kwargs),
                "by": render_scatter_by(x, y, x > 3, color_key=["red", "blue"], transfer="linear", **kwargs),
                "value": render_scatter_value(x, y, x - 0.5, op="mean", **kwargs)}

    expected = draw()
    assert expected["by"][0, :, [0, 2]].T.tolist() == [[255, 0]] * 3 + [[0, 255]] * 3
    for module, name, results in (
            (core, "_COLORMAP_SHADER", ["(f32(c) - lo) / span"]),
            (aggregators, "_CAT_COLORMAP_SHADER", ["(f32(total) - lo) / span", "rgb / f32(total)"]),
            (aggregators, "_VAL_COLORMAP_SHADER", ["(v - lo) / span"])):
        code = getattr(module, name)
        for result in results:
            assert result in code
            code = code.replace(result, f"({result}) * {error}")
        monkeypatch.setattr(module, name, code)
    for name, image in draw().items():
        np.testing.assert_array_equal(image, expected[name], err_msg=name)


def test_non_finite_values_are_ignored():
    x = np.array([0.1, 0.1, 0.9])
    y = np.full(3, 0.5)
    for op in ("max", "sum", "mean"):
        image = render_scatter_value(
            x, y, [2.0, np.nan, 4.0], op=op, cmap_name="gray", vmin=0,
            plot_width=2, plot_height=1, x_range=(0, 1), y_range=(0, 1))
        assert image[0, :, 0].tolist() == [127, 255], op
    with pytest.raises(ValueError, match="values >= 0"):
        render_scatter_value(x, y, [np.nan, -1.0, 1.0])


def test_timestamps_keep_their_resolution():
    x = 1.7e9 + np.linspace(0, 100, 1000)
    y = np.random.default_rng(4).random(1000)
    counts = rasterize_points(x, y, plot_width=100, plot_height=10)
    assert counts.sum() == 1000
    assert (counts.sum(axis=0) > 0).all()
    assert np.abs(counts - _histogram(x, y, 100, 10)).max() <= 1


def test_constant_coordinate_lands_in_the_middle():
    counts = rasterize_points(np.full(5, 3.0), np.arange(5.0), plot_width=11, plot_height=5)
    assert counts[:, 5].tolist() == [1] * 5
    assert counts.sum() == 5


def test_constant_huge_coordinate_is_drawn():
    # Nanosecond timestamps: 0.5 is less than the distance between two float64 numbers here.
    counts = rasterize_points(np.full(4, 1.7e18), np.arange(4.0), plot_width=11, plot_height=4)
    assert counts.sum() == 4


def test_wgpu_scatter_extent_ignores_nan():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax, image = wgpu_scatter(np.array([0.0, 2.0, np.nan]), np.array([1.0, 3.0, 9.0]),
                             plot_width=20, plot_height=20)
    assert list(image.get_extent()) == [0.0, 2.0, 1.0, 3.0]
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("points", [[], [np.nan, np.nan]])
def test_nothing_to_draw_is_transparent(points):
    x = np.array(points)
    for name, image in _render_all(x, x, plot_width=30, plot_height=20).items():
        assert image.shape == (20, 30, 4), name
        assert image.dtype == np.uint8, name
        assert not image.any(), name
    assert not rasterize_points(x, x, plot_width=30, plot_height=20).any()


def test_empty_matplotlib_scatter():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax, image = wgpu_scatter(np.array([]), np.array([]), plot_width=20, plot_height=20)
    assert np.isfinite(image.get_extent()).all()
    plt.close(ax.figure)


# ---------------------------------------------------------------------------
# Colormaps
# ---------------------------------------------------------------------------

def test_custom_colormaps_keep_their_own_colors():
    from matplotlib.colors import ListedColormap
    x = y = np.array([0.5])
    for color in ([1, 0, 0], [0, 0, 1]):
        image = render_scatter_gpu(x, y, plot_width=1, plot_height=1, transfer="linear",
                                   cmap_name=ListedColormap([color]))
        assert image[0, 0, :3].tolist() == [255 * c for c in color]


# ---------------------------------------------------------------------------
# More work than one dispatch dimension holds (65,535 groups)
# ---------------------------------------------------------------------------

def test_five_million_points():
    x, y = np.random.default_rng(5).random((2, 5_000_000))
    ranges = dict(x_range=(0, 1), y_range=(0, 1))
    counts = rasterize_points(x, y, plot_width=200, plot_height=100, **ranges)
    expected = _histogram(x, y, 200, 100, **ranges)
    assert counts.sum() == 5_000_000
    assert np.abs(counts - expected).max() <= 2

    # A point past the first 65,535 groups must keep its own category and value.
    x[-1] = y[-1] = 1.0
    x[:-1] *= 0.5
    last = np.zeros(len(x), dtype=int)
    last[-1] = 1
    by = render_scatter_by(x, y, last, color_key=["red", "blue"],
                           plot_width=200, plot_height=100, **ranges)
    assert by[-1, -1, :3].tolist() == [0, 0, 255]
    assert by[:, :100, 2].max() == 0
    for op in ("max", "sum", "mean"):
        value = render_scatter_value(x, y, last, op=op, cmap_name="gray", vmin=0, vmax=1,
                                     plot_width=200, plot_height=100, **ranges)
        assert value[-1, -1].tolist() == [255] * 4, op
        assert value[:, :100, 0].max() == 0, op


@pytest.mark.parametrize("name", ["count", "by", "max", "mean"])
def test_canvas_of_4096_by_4096(name):
    # The densest pixel sits in the last row, which the reduction reaches only
    # through the second dispatch dimension.
    x = np.array([0.0, 1.0, 1.0, 1.0])
    y = np.array([0.0, 1.0, 1.0, 1.0])
    values = np.array([1.0, 3.0, 3.0, 3.0])
    kwargs = dict(plot_width=4096, plot_height=4096, transfer="linear", vmin=0)
    image = {
        "count": lambda: render_scatter_gpu(x, y, cmap_name="gray", **kwargs),
        "by": lambda: render_scatter_by(x, y, [0] * 4, color_key=["white"], **kwargs),
        "max": lambda: render_scatter_value(x, y, values, op="max", cmap_name="gray", **kwargs),
        "mean": lambda: render_scatter_value(x, y, values, op="mean", cmap_name="gray", **kwargs),
    }[name]()
    assert np.count_nonzero(image[..., 3]) == 2
    assert image[-1, -1].tolist() == [255] * 4
    assert image[0, 0, 3] == 85
