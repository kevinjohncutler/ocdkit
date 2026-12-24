"""The GPU line renderer: memory it keeps, large canvases, and silent output."""
import gc
import subprocess
import sys

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")

import ocdkit.wgpu as ow  # noqa: E402
from ocdkit.wgpu import lines  # noqa: E402

MB = 1 << 20


@pytest.fixture(autouse=True)
def _own_cache():
    try:
        ow.get_device()
    except Exception:
        pytest.skip("no wgpu adapter available")
    lines._RENDERER_CACHE.clear()
    yield
    lines._RENDERER_CACHE.clear()


def _spectra(n_lines=50, n_points=200, seed=0):
    rng = np.random.default_rng(seed)
    wave = np.sin(np.linspace(0, 9, n_points) + rng.random((n_lines, 1)))
    return (wave * rng.random((n_lines, 1)) + 1.0).astype(np.float32)


def _gpu_bytes():
    gc.collect()
    return sum(o.size for o in gc.get_objects() if issubclass(type(o), wgpu.GPUBuffer))


def test_memory_follows_the_canvas_and_stays_bounded():
    before = _gpu_bytes()
    data = _spectra()
    sizes = [(300 + i, 80) for i in range(10)]
    for width, height in sizes:
        ow.render_spectra_wgpu(data, width, height)
    assert list(lines._RENDERER_CACHE) == sizes[-4:]
    # Six canvas-sized buffers of 4 bytes per pixel for each cached renderer.
    assert _gpu_bytes() - before < 4 * 6 * 4 * 310 * 80 + MB


def test_line_data_is_released_after_the_render():
    small, large = _spectra(), _spectra(20_000)
    renderer = lines.DensityLineRenderer(160, 90)
    kwargs = dict(plot_width=160, plot_height=90, x_range=(0, 200), y_range=(0, 2))
    ow.rasterize_spectra(small, renderer=renderer, **kwargs)
    idle = _gpu_bytes()
    grown = ow.rasterize_spectra(large, renderer=renderer, **kwargs)
    assert _gpu_bytes() - idle < MB
    fresh = lines.DensityLineRenderer(160, 90)
    np.testing.assert_array_equal(
        grown, ow.rasterize_spectra(large, renderer=fresh, **kwargs))


def test_cache_keeps_the_most_recently_used():
    get = lines.get_renderer
    first = get(40, 30)
    for width in (41, 42, 43):
        get(width, 30)
    assert get(40, 30) is first
    get(44, 30)
    assert list(lines._RENDERER_CACHE) == [(42, 30), (43, 30), (40, 30), (44, 30)]
    # Callers may also use the cache as a plain dict; the limit still holds.
    for width in range(50, 60):
        lines._RENDERER_CACHE[(width, 30)] = first
        assert lines._RENDERER_CACHE.get((width, 30)) is first
    assert len(lines._RENDERER_CACHE) == 4


def test_a_dropped_renderer_still_works_for_its_holder():
    data = _spectra()
    kwargs = dict(plot_width=60, plot_height=40, x_range=(0, 200), y_range=(0, 2))
    held = lines.get_renderer(60, 40)
    expected = ow.rasterize_spectra(data, renderer=held, **kwargs)
    for width in range(61, 66):
        lines.get_renderer(width, 40)
    assert (60, 40) not in lines._RENDERER_CACHE
    np.testing.assert_array_equal(ow.rasterize_spectra(data, renderer=held, **kwargs), expected)


def test_prewarm_is_used_by_the_next_render():
    ow.prewarm(70, 50)
    renderer = lines._RENDERER_CACHE[(70, 50)]
    ow.render_spectra_wgpu(_spectra(), 70, 50)
    assert list(lines._RENDERER_CACHE) == [(70, 50)]
    assert lines._RENDERER_CACHE[(70, 50)] is renderer


def test_threads_can_share_a_canvas_size():
    # A failure ends Python without an exception, so this runs in its own process.
    code = '''
import threading
import numpy as np
from ocdkit.wgpu import rasterize_spectra
data = np.random.default_rng(0).random((30, 200))
draw = lambda: rasterize_spectra(data, plot_width=100, plot_height=80, x_range=(0, 200), y_range=(0, 1))
expected, same = draw(), []
work = lambda: same.extend(np.array_equal(draw(), expected) for _ in range(15))
threads = [threading.Thread(target=work) for _ in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
assert len(same) == 60 and all(same)
'''
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]


def test_too_many_values_for_the_adapter(monkeypatch):
    renderer = lines.DensityLineRenderer(60, 40)
    monkeypatch.setattr(lines, "_max_storage_bytes", lambda device: 1000)
    with pytest.raises(ValueError, match="10,000 values"):
        ow.rasterize_spectra(_spectra(), plot_width=60, plot_height=40, renderer=renderer,
                             x_range=(0, 200), y_range=(0, 2))


def test_nothing_is_printed(capsys, monkeypatch):
    monkeypatch.setattr(lines, "_GPU_CONTEXT", None)
    ow.render_spectra_wgpu(_spectra(), 60, 40)
    ow.rasterize_spectra(_spectra(), plot_width=60, plot_height=40,
                         x_range=(0, 200), y_range=(0, 2))
    ow.render_spectral_rgb(np.ones((2, 4, 4), np.uint16), np.ones((2, 3)), [2])
    ow.generate_point_data(2, 2, 10, 60, 40, 1.0)
    assert capsys.readouterr().out == ""


def _assert_same_image(image, expected):
    """Like np.array_equal, with the size and the place of a difference."""
    assert image.shape == expected.shape
    step = np.abs(image.astype(int) - expected).max(axis=-1)
    if step.any():
        rows, cols = np.nonzero(step)
        pytest.fail(f"{rows.size} of {step.size} pixels differ, by up to {step.max()} of 255, in rows "
                    f"{rows.min()}-{rows.max()} and columns {cols.min()}-{cols.max()}. The first one is "
                    f"{image[rows[0], cols[0]].tolist()} instead of {expected[rows[0], cols[0]].tolist()}")


@pytest.mark.parametrize("error", ["0.9999995", "1.0000005"])
@pytest.mark.parametrize("transfer_fn", ["eq_hist", "linear", "log", "cbrt"])
def test_colors_do_not_depend_on_the_last_digits_of_an_adapter(monkeypatch, transfer_fn, error):
    # WGSL allows errors of a few units in the last place in a division or a power, and
    # adapters differ in it. The shader with such errors stands for the other adapters.
    kwargs = dict(width=400, height=300, transfer_fn=transfer_fn)
    data = _spectra()
    expected, _ = ow.render_spectra_wgpu(data, force_cpu_colormap=True, **kwargs)
    code = lines.COLORMAP_SHADER
    for result in ("f32(d_clamped - min_density) / range", "pow(clamp(v, 0.0, 1.0), color_scale)",
                   "pow(edge_raw, edge_alpha_gamma)"):
        assert code.count(result) == 1
        code = code.replace(result, f"({result}) * {error}")
    monkeypatch.setattr(lines, "COLORMAP_SHADER", code)
    monkeypatch.setattr(lines, "_GPU_CONTEXT", None)
    lines._RENDERER_CACHE.clear()
    image, _ = ow.render_spectra_wgpu(data, **kwargs)
    _assert_same_image(image, expected)


@pytest.mark.parametrize("transfer_fn", ["eq_hist", "linear"])
def test_canvas_of_4096_by_4096(transfer_fn):
    # The colors need one workgroup more than one dispatch dimension holds.
    # The same colors computed on the CPU are the reference.
    kwargs = dict(width=4096, height=4096, transfer_fn=transfer_fn)
    data = np.random.default_rng(0).random((30, 50))
    image, _ = ow.render_spectra_wgpu(data, **kwargs)
    expected, _ = ow.render_spectra_wgpu(data, force_cpu_colormap=True, **kwargs)
    assert image[-1].any()
    _assert_same_image(image, expected)


def test_scatter_mode_draws_every_one_of_17_million_points():
    n = 256 * 65_535 + 1000
    x = np.full(n, 10.5, np.float32)
    x[-1000:] = 20.5
    renderer = lines.DensityLineRenderer(32, 8)
    density, _ = renderer.render(x, np.full(n, 4.5, np.float32), 1, n, 0.0,
                                 mode="scatter", return_density=True)
    counts = density / renderer.COVERAGE_SCALE
    assert counts[4, 20] == 1000
    assert counts.sum() == n
