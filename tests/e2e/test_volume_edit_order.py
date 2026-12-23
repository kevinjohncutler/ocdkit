"""Edits of a volume over a slow connection, and with a second image opened in the same
session: each edit has to reach the stack it was made on, in the order it was made, and a failed save has to be shown."""
from __future__ import annotations

import time

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from ocdkit.viewer.session import SESSION_MANAGER

SHAPE = (6, 40, 50)
STROKE = "window.__onViewerStroke([1000, 1001, 1002], [3])"


def _stack(folder, name, masks=True):
    rng = np.random.default_rng(0)
    tifffile.imwrite(folder / f"{name}.tif", rng.integers(0, 4000, SHAPE).astype(np.uint16))
    if masks:
        labels = np.zeros(SHAPE, np.uint16)
        labels[:, 4:10, 4:10] = 1
        tifffile.imwrite(folder / f"{name}_masks.tif", labels)
    return folder / f"{name}.tif"


def _open(pg, server, path):
    """Show the volume at ``path``. Returns its server session."""
    pg.goto(server["url"])
    sid = pg.evaluate("window.__VIEWER_CONFIG__.sessionId")
    assert pg.request.post(server["url"] + "/api/open_image", data={"sessionId": sid, "path": str(path)}).ok
    pg.reload(wait_until="networkidle")
    pg.wait_for_function("!!(window.__volumeMode && window.__onViewerStroke)")
    return SESSION_MANAGER.get(sid)


def _slow_strokes(pg):
    """Strokes take 0.4 s to reach the server, as a large slice does over a slow line."""
    pg.evaluate("""() => {
        const send = window.fetch;
        window.fetch = async (url, init) => {
            if (String(url).includes('/api/paint_sphere/')) await new Promise((r) => setTimeout(r, 400));
            return send(url, init);
        }; }""")


@pytest.mark.parametrize("masks", [True, False], ids=["masks", "no masks yet"])
def test_an_undo_waits_for_the_stroke_before_it(page, viewer_server, tmp_path, masks):
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks))
    _slow_strokes(page)
    page.evaluate(STROKE + "; undo()")
    page.wait_for_timeout(1500)
    assert np.count_nonzero(state.current_mask_volume) == (6 * 36 if masks else 0)
    assert np.count_nonzero(page.evaluate("Array.from(maskValues)")) == (36 if masks else 0)
    assert SESSION_MANAGER.can_redo(state) and not SESSION_MANAGER.can_undo(state)


def test_opening_another_stack_waits_for_the_strokes(page, viewer_server, tmp_path):
    a, b = (_stack(tmp_path, name) for name in "ab")
    state = _open(page, viewer_server, a)
    _slow_strokes(page)
    with page.expect_navigation(wait_until="networkidle"):
        page.evaluate("(path) => { " + STROKE + "; ViewerFileNav.openImageByPath(path); }", str(b))
    assert state.current_path == b and np.count_nonzero(state.current_mask_volume) == 6 * 36
    assert np.count_nonzero(tifffile.imread(tmp_path / "a_masks_edited.tif")) == 6 * 36 + 3


def test_a_stroke_does_not_go_into_the_stack_of_another_tab(page, viewer_server, tmp_path):
    a, b = (_stack(tmp_path, name) for name in "ab")
    state = _open(page, viewer_server, a)
    other = page.context.new_page()
    assert _open(other, viewer_server, b) is state
    page.evaluate(STROKE)
    page.wait_for_function("document.getElementById('volumeStatus').textContent.includes('another image')")
    assert np.count_nonzero(state.current_mask_volume) == 6 * 36
    page.evaluate("undo()")
    other.evaluate(STROKE)
    time.sleep(0.5)
    assert np.count_nonzero(state.current_mask_volume) == 6 * 36 + 3


def test_a_failed_save_of_the_last_edit_is_shown(page, viewer_server, tmp_path, monkeypatch):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))

    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(SESSION_MANAGER, "_write_mask_atomic", full_disk)
        page.evaluate(STROKE)
        page.wait_for_function(
            "document.getElementById('volumeStatus').textContent.includes('No space left on device')", timeout=6000)
    assert page.request.post(f"{viewer_server['url']}/api/save_mask/{state.session_id}?pending=1").ok
    assert np.count_nonzero(tifffile.imread(tmp_path / "a_masks_edited.tif")) == 6 * 36 + 3
