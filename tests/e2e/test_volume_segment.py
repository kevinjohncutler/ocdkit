"""The Segment button on a stack: the slice on screen gets its own cells and keeps them."""

from __future__ import annotations

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

BAR = {z: (3 + 5 * z, 8 + 5 * z) for z in range(11)}      # first and last row on slice z


@pytest.fixture
def stack(browser, viewer_server, tmp_path):
    data = np.random.default_rng(0).integers(0, 50, (11, 64, 80)).astype(np.uint16)
    for z, (first, last) in BAR.items():
        data[z, first:last + 1, 5:75] = 3000       # along Y still larger than the smallest cell
    tifffile.imwrite(tmp_path / "bars.tif", data)
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = context.new_page()
    pg.on("pageerror", lambda exc: pytest.fail(f"JS pageerror: {exc}"))
    pg.goto(viewer_server["url"])
    pg.evaluate("""(path) => fetch('/api/open_image', {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId: window.__VIEWER_CONFIG__.sessionId, path }) })""",
                str(tmp_path / "bars.tif"))
    pg.reload()
    pg.wait_for_function("() => window.__volumeMode && document.getElementById('segmentButton')")
    pg.wait_for_load_state("networkidle")
    yield pg
    context.close()


def _show(pg, z):
    pg.evaluate("(z) => window.__volumeMode.showSlice(z)", z)


def _rows(pg):
    """First and last row with cells on screen, or None."""
    return pg.evaluate("""() => {
        const rows = [];
        window.__viewerGetMask().forEach((v, i) => { if (v) rows.push(Math.floor(i / imgWidth)); });
        return rows.length ? [Math.min(...rows), Math.max(...rows)] : null;
    }""")


def _segment(pg):
    pg.evaluate("() => setSegmentStatus('')")
    pg.click("#segmentButton")
    pg.wait_for_function(
        "() => document.getElementById('segmentStatus').textContent && !isSegmenting", timeout=20000)
    assert pg.evaluate("() => document.getElementById('segmentStatus').textContent") == \
        "Segmentation complete."


def test_segment_works_on_the_slice_on_screen(stack):
    for z in (1, 9):
        _show(stack, z)
        _segment(stack)
        assert _rows(stack) == list(BAR[z])
    _show(stack, 2)
    assert _rows(stack) is None                    # never segmented
    _show(stack, 1)
    assert _rows(stack) == list(BAR[1])            # kept
    assert stack.evaluate("() => window.__viewerVolumeActive()")

    # along Y: the page shows (Z, X), and row 10 crosses the bar of slice 1
    stack.evaluate("() => window.__volumeMode.setAxis(1)")
    stack.wait_for_function("() => imgHeight === 11")
    stack.wait_for_load_state("networkidle")
    _show(stack, 10)
    _segment(stack)
    assert _rows(stack) == [1, 1]


def test_segment_after_an_axis_switch_and_another_tab(stack, tmp_path):
    """The run must not write into a stack that another tab opened."""
    stack.evaluate("() => window.__volumeMode.setAxis(1)")
    stack.wait_for_function("() => imgHeight === 11")
    stack.wait_for_load_state("networkidle")
    tifffile.imwrite(tmp_path / "other.tif", np.zeros((11, 64, 80), np.uint16))
    stack.evaluate("""(path) => fetch('/api/open_image', {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ sessionId: window.__VIEWER_CONFIG__.sessionId, path }) })""",
                   str(tmp_path / "other.tif"))
    stack.evaluate("() => runSegmentation()")
    status = stack.evaluate("() => document.getElementById('segmentStatus').textContent")
    assert "other.tif" in status


def test_axis_switch_during_a_run_keeps_the_cells(stack, viewer_server):
    """The server writes the cells even if the page looks at another axis by then."""
    _show(stack, 5)
    stack.route("**/api/segment", lambda route: (stack.wait_for_timeout(600), route.continue_()))
    stack.evaluate("() => { runSegmentation(); }")
    stack.evaluate("() => window.__volumeMode.setAxis(1)")
    stack.wait_for_function("() => imgHeight === 11 && !isSegmenting", timeout=20000)
    stack.wait_for_load_state("networkidle")
    _show(stack, 30)                               # row 30 crosses the bar of slice 5
    assert _rows(stack) == [5, 5]
