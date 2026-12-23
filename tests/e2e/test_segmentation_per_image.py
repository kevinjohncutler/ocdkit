"""A segmentation belongs to one image: opening another one starts fresh."""

from __future__ import annotations

import threading

import numpy as np
import pytest

imageio = pytest.importorskip("imageio.v2")

from ocdkit.viewer.plugins.base import SegmentationPlugin  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402

CENTERS = {"a": (60, 60), "b": (190, 130)}      # (y, x) of the one cell in each image


@pytest.fixture
def folder(tmp_path):
    yy, xx = np.mgrid[:256, :256]
    for name, (y, x) in CENTERS.items():
        cell = (yy - y) ** 2 + (xx - x) ** 2 < 20 ** 2
        imageio.imwrite(tmp_path / f"{name}.png", np.where(cell, 220, 20).astype(np.uint8))
    return tmp_path


@pytest.fixture
def model(viewer_server):
    """A plugin that keeps its last output for ``resegment``, as a model does."""
    kept = {}
    go = threading.Event()
    go.set()

    def rebuild(params):
        gray = kept["image"] if kept["image"].ndim == 2 else kept["image"][..., 0]
        return (gray > 100).astype(np.int32)

    def run(image, params):
        kept["image"] = np.asarray(image)
        go.wait(20)
        return rebuild(params)

    REGISTRY.register(SegmentationPlugin(name="kept_output", version="1", description="",
                                         widgets=[], run=run, resegment=rebuild))
    ACTIVE_PLUGIN.select("kept_output")
    yield go
    go.set()
    ACTIVE_PLUGIN.select("threshold")
    REGISTRY.unregister("kept_output")


def _open(page, path):
    page.evaluate("(p) => ViewerFileNav.openImageByPath(p)", str(path))
    page.wait_for_function("(p) => currentImagePath === p", arg=str(path), timeout=10000)
    page.wait_for_function("() => originalImageData && originalImageData.width === imgWidth",
                           timeout=10000)
    page.wait_for_timeout(400)


def _center(page):
    """Mean (y, x) of the painted pixels, or None for an empty mask."""
    found = page.evaluate("""() => {
        let n = 0, y = 0, x = 0;
        maskValues.forEach((v, i) => { if (v) { n += 1; y += Math.floor(i / imgWidth); x += i % imgWidth; } });
        return n ? [y / n, x / n] : null;
    }""")
    return None if found is None else tuple(round(v) for v in found)


def test_slider_on_the_next_image_shows_its_own_cells(page, folder, model):
    _open(page, folder / "a.png")
    page.evaluate("() => runSegmentation()")
    assert _center(page) == CENTERS["a"]
    _open(page, folder / "b.png")
    assert _center(page) is None
    assert page.evaluate("() => canRebuildMask") is False
    assert page.evaluate("() => document.getElementById('segmentStatus').textContent") == ""
    page.evaluate("() => scheduleMaskRebuild({ interactive: true })")
    page.wait_for_function("() => !isSegmenting && maskHasNonZero", timeout=20000)
    assert _center(page) == CENTERS["b"]
    page.evaluate("() => { canRebuildMask = true; return triggerMaskRebuild(); }")
    assert _center(page) == CENTERS["b"]


def test_late_answer_is_not_shown_on_the_next_image(page, folder, model):
    _open(page, folder / "a.png")
    model.clear()
    page.evaluate("() => { window.__run = runSegmentation(); }")
    page.wait_for_function("() => isSegmenting", timeout=5000)
    _open(page, folder / "b.png")
    model.set()
    page.evaluate("() => window.__run")
    page.wait_for_timeout(300)
    assert _center(page) is None
    status = page.evaluate("() => document.getElementById('segmentStatus').textContent")
    assert status == ""
    page.evaluate("() => runSegmentation()")
    assert _center(page) == CENTERS["b"]


def test_segment_works_on_the_sample_image(page, model):
    assert page.evaluate("() => currentImagePath") is None
    page.evaluate("() => runSegmentation()")
    assert page.evaluate("() => document.getElementById('segmentStatus').textContent") == \
        "Segmentation complete."


def test_segment_on_the_sample_image_after_another_tab_opened_a_file(page, folder, model):
    other = page.context.new_page()
    try:
        other.goto(page.url)
        _open(other, folder / "b.png")
        page.evaluate("() => runSegmentation()")
        assert _center(page) is None
        status = page.evaluate("() => document.getElementById('segmentStatus').textContent")
        assert "b.png" in status
    finally:
        other.close()


def test_segment_says_that_another_tab_opened_another_image(page, folder, model):
    _open(page, folder / "a.png")
    session = page.evaluate("() => sessionId")
    other = page.context.new_page()
    try:
        other.goto(page.url)
        assert other.evaluate("() => sessionId") == session
        _open(other, folder / "b.png")
        page.evaluate("() => runSegmentation()")
        assert _center(page) is None
        status = page.evaluate("() => document.getElementById('segmentStatus').textContent")
        assert "b.png" in status
    finally:
        other.close()
