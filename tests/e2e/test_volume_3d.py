"""The 3D view in a real browser, with its real server: edits made in it and next to
it, and what the user sees when something goes wrong.

Needs Google Chrome (WebGPU in headless mode); skipped without it.
"""
from __future__ import annotations

import contextlib

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
iio = pytest.importorskip("imageio.v3")

from ocdkit.viewer.session import SESSION_MANAGER


def _write_cells(folder, shape=(40, 48, 48), step=9, size=8):
    """A volume of cube-shaped cells in rows (another cell is behind every cell), and
    its masks. Returns the two paths."""
    img = np.random.default_rng(0).integers(0, 300, shape).astype(np.uint16)
    masks = np.zeros(shape, np.uint16)
    corners = np.stack(np.meshgrid(*(np.arange(2, n - size, step) for n in shape), indexing="ij"), -1)
    for label, (z, y, x) in enumerate(corners.reshape(-1, 3), start=1):
        cell = np.s_[z:z + size, y:y + size, x:x + size]
        masks[cell] = label
        img[cell] += 2000
    tifffile.imwrite(folder / "cells.tif", img)
    tifffile.imwrite(folder / "cells_masks.tif", masks)
    return folder / "cells.tif", folder / "cells_masks.tif"


@contextlib.contextmanager
def _volume_page(browser, server, path):
    """A page showing the slices of the volume at ``path``; ``pg.volume`` is its server
    session."""
    ctx = browser.new_context(viewport={"width": 1000, "height": 700}, color_scheme="dark")
    try:
        pg = ctx.new_page()
        pg.goto(server["url"])
        if not pg.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
            pytest.skip("no WebGPU adapter")
        sid = pg.evaluate("window.__VIEWER_CONFIG__.sessionId")
        assert pg.request.post(server["url"] + "/api/open_image", data={"sessionId": sid, "path": str(path)}).ok
        pg.reload(wait_until="networkidle")
        pg.wait_for_function("window.__volumeMode")
        pg.volume = SESSION_MANAGER.get(sid)
        yield pg
    finally:
        ctx.close()


def _show(pg, mode):
    pg.evaluate("(m) => window.__volumeMode.setMode(m)", mode)
    assert pg.evaluate("window.__volumeMode.getMode()") == mode


def _center(pg):
    """The page point the 3D view turns about."""
    return pg.evaluate("(({ x, y }) => [x, y])(window.__viewerVisibleCenter())")


def _delete_at(pg, x, y):
    """Click the 3D view with the fill tool and label 0, which deletes the cell there."""
    pg.evaluate("selectToolMode('fill'); window.__viewerSetCurrentColor(0);")
    with pg.expect_response("**/api/ncolor_volume/**"):     # (the view gets the result)
        pg.mouse.click(x, y)
    pg.wait_for_timeout(300)                                # (and any request too many)


def _cells(pg):
    return np.unique(pg.volume.current_mask_volume).size - 1


def _colored(pg):
    """The part of the 3D view between the panels that shows label colors."""
    img = iio.imread(pg.screenshot(), extension=".png")[:, 260:-260, :3].astype(int)
    return float(np.mean(img.max(-1) - img.min(-1) > 60))


def test_one_click_deletes_one_cell_after_slice_edits(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        counts = [_cells(pg)]
        for dx in (0, 14, -14):
            _show(pg, "3d")
            _delete_at(pg, x + dx, y)
            counts.append(_cells(pg))
            _show(pg, "2d")
            with pg.expect_response("**/api/mask_slice/**"):
                pg.evaluate("window.__onViewerStroke([0], [0])")
        assert counts == [100, 99, 98, 97]


def test_labels_loaded_into_an_open_3d_view(gpu_browser, viewer_server, tmp_path):
    path, masks = _write_cells(tmp_path)
    later = masks.rename(tmp_path / "later.tif")
    with _volume_page(gpu_browser, viewer_server, path) as pg:
        _show(pg, "3d")
        pg.evaluate("window.firstView = window.__volumeMode.gpu()")
        assert _colored(pg) < 0.01
        later.rename(masks)
        with pg.expect_response("**/api/ncolor_volume/**"):
            pg.click("#loadMasksButton")
        pg.wait_for_timeout(300)
        assert _colored(pg) > 0.2
        assert pg.evaluate("window.firstView === window.__volumeMode.gpu()")
        _delete_at(pg, *_center(pg))
        assert _cells(pg) == 99


def test_slices_show_an_edit_made_in_3d(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        _show(pg, "3d")
        before = pg.volume.current_mask_volume.copy()
        _delete_at(pg, x, y)
        z = int(np.nonzero(before != pg.volume.current_mask_volume)[0][0])
        _show(pg, "2d")
        pg.evaluate("(z) => window.__volumeMode.showSlice(z)", z)
        _show(pg, "3d")
        with pg.expect_response("**/api/mask_slice/**"):
            pg.evaluate("window.__viewerVolumeUndo()")
        pg.wait_for_timeout(300)
        _delete_at(pg, x, y)
        _show(pg, "2d")
        shown = np.array(pg.evaluate("Array.from(maskValues)")).reshape(before.shape[1:]) > 0
        np.testing.assert_array_equal(shown, pg.volume.current_mask_volume[z] > 0)
        assert not np.array_equal(shown, before[z] > 0)
