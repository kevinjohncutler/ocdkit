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


def _write_cells(folder, shape=(40, 48, 48), step=9, size=8, **tags):
    """A volume of cube-shaped cells in rows (another cell is behind every cell), and
    its masks; ``tags`` go to the volume's file. Returns the two paths."""
    img = np.random.default_rng(0).integers(0, 300, shape).astype(np.uint16)
    masks = np.zeros(shape, np.uint16)
    corners = np.stack(np.meshgrid(*(np.arange(2, n - size, step) for n in shape), indexing="ij"), -1)
    for label, (z, y, x) in enumerate(corners.reshape(-1, 3), start=1):
        cell = np.s_[z:z + size, y:y + size, x:x + size]
        masks[cell] = label
        img[cell] += 2000
    tifffile.imwrite(folder / "cells.tif", img, **tags)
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


def test_clear_all_masks_in_3d(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        _show(pg, "3d")
        assert _colored(pg) > 0.2
        pg.click("#clearMasksButton")
        with pg.expect_response("**/api/ncolor_volume/**"):
            pg.click(".omni-confirm-primary")
        pg.wait_for_timeout(300)
        assert _cells(pg) == 0 and _colored(pg) < 0.01
        with pg.expect_response("**/api/ncolor_volume/**"):
            pg.click("#undoButton")
        pg.wait_for_timeout(300)
        assert _cells(pg) == 100 and _colored(pg) > 0.2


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


def _status(pg, text):
    """What the status line says once ``text`` can be read there. It comes with a frame of the
    3D view, and fades in, and both take long where the view is drawn in software."""
    return pg.wait_for_function("""(text) => {
        const el = document.getElementById('volumeStatus');
        return el && getComputedStyle(el).opacity === '1' && el.textContent.includes(text) && el.textContent; }""",
        arg=text).json_value()


def _drag(pg, x, y, dx):
    pg.mouse.move(x, y)
    pg.mouse.down()
    pg.mouse.move(x + dx, y, steps=6)
    pg.mouse.up()


def test_refused_edits_are_reported(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        before = pg.volume.current_mask_volume.copy()
        # a slice edit without a connection: the stroke goes from the slice as well
        pg.route("**/api/paint_sphere/**", lambda route: route.abort())
        slice_labels = pg.evaluate("Array.from(maskValues)")
        pg.evaluate("maskValues[0] = 1; window.__onViewerStroke([0], [1])")
        _status(pg, "not saved")
        assert pg.evaluate("Array.from(maskValues)") == slice_labels
        # an erase stroke in 3D that the server refuses, giving its reason
        _show(pg, "3d")
        pg.route("**/api/paint_balls/**", lambda route: route.fulfill(
            status=400, json={"ok": False, "error": "paint_failed", "detail": "too many points"}))
        pg.evaluate("selectToolMode('erase')")
        with pg.expect_response("**/api/ncolor_volume/**"):
            _drag(pg, x, y, 10)
        assert _status(pg, "too many points") == "Stroke not saved: too many points"
        np.testing.assert_array_equal(pg.volume.current_mask_volume, before)
        # turning the view shows the frame rate, but not in place of the message
        pg.evaluate("selectToolMode('draw')")
        _drag(pg, x, y, 60)
        pg.wait_for_timeout(500)
        assert _status(pg, "too many points") == "Stroke not saved: too many points"


def _labeled(pg):
    """How many voxels of the 3D view have a label."""
    return pg.evaluate("window.__volumeGPU._labHost.reduce((n, v) => n + (v ? 1 : 0), 0)")


@pytest.mark.parametrize("end", ["pointerup", "pointercancel"])
def test_late_labels_do_not_bring_back_what_a_stroke_erases(gpu_browser, viewer_server, tmp_path, end):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        _show(pg, "3d")
        pg.evaluate("""() => {
            selectToolMode('erase');
            const send = window.fetch;
            window.fetch = async (url, init) => {              // the labels take a second
                const reply = await send(url, init);
                if (String(url).includes('/api/ncolor_volume/')) await new Promise((r) => setTimeout(r, 1000));
                return reply;
            }; }""")
        with pg.expect_response("**/api/paint_balls/**"):
            _drag(pg, x - 60, y, 20)
        first = _labeled(pg)
        pg.mouse.move(x + 40, y)
        pg.mouse.down()                                        # held while the labels of the first one arrive
        pg.mouse.move(x + 60, y, steps=6)
        both = _labeled(pg)
        assert both < first
        pg.wait_for_timeout(1500)
        assert _labeled(pg) == both
        if end == "pointercancel":
            pg.evaluate("document.getElementById('volumeViewer').dispatchEvent(new PointerEvent('pointercancel'))")
            pg.mouse.move(x + 90, y, steps=6)                  # (no longer part of the stroke)
        else:
            pg.mouse.up()
        for _ in range(8):
            assert _labeled(pg) == both
            pg.wait_for_timeout(250)
        assert np.count_nonzero(pg.volume.current_mask_volume) == both
        pg.mouse.up()


def test_failed_autosave_is_reported(gpu_browser, viewer_server, tmp_path):
    """The server saves some time after an edit; the replies to later edits carry the error."""
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        errors, now = iter(["disk full", "disk full", None, "disk full"]), [None]

        def add_error(route):
            reply = route.fetch()
            if "/fill_ray/" in route.request.url:
                now[0] = next(errors)
            route.fulfill(response=reply, json={**reply.json(), "saveError": now[0]})

        for path in ("fill_ray", "ncolor_map"):                 # (both say how the last save went)
            pg.route(f"**/api/{path}/**", add_error)
        # (and the page asks once more, 2 seconds after the last edit)
        pg.route("**/api/save_mask/**&pending=1", lambda route: route.fulfill(
            status=500, json={"ok": False, "error": "save_failed", "detail": now[0]}) if now[0] else route.continue_())
        _show(pg, "3d")
        _delete_at(pg, x, y)
        notice = pg.locator('[data-notice="label-file"]')       # stays up until a save works
        assert "disk full" in notice.inner_text()
        _delete_at(pg, x + 14, y)
        assert "disk full" in notice.inner_text()
        _delete_at(pg, x - 14, y)
        assert notice.count() == 0
        _delete_at(pg, x, y + 14)
        notice.get_by_role("button", name="Try again").click()
        pg.get_by_text("to cells_masks_edited.tif.").wait_for()
        assert (tmp_path / "cells_masks_edited.tif").exists()


def test_save_waits_for_a_fill(gpu_browser, viewer_server, tmp_path):
    """The view first asks which cell is under the cursor. Save comes after both requests."""
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        cells = _cells(pg)
        _show(pg, "3d")
        pg.evaluate("selectToolMode('fill'); window.__viewerSetCurrentColor(0);")
        for name in ("pick_ray", "fill_ray"):
            pg.route(f"**/api/{name}/**", lambda route: (pg.wait_for_timeout(300), route.continue_()))
        pg.mouse.click(x, y)
        pg.keyboard.press("ControlOrMeta+s")
        pg.get_by_text(f"Saved {cells - 1} cells to cells_masks_edited.tif.").wait_for(timeout=10000)
        assert np.unique(tifffile.imread(tmp_path / "cells_masks_edited.tif")).size == cells

        with pg.expect_response("**/api/pick_ray/**") as miss:      # beside the cells: nothing to fill
            pg.mouse.click(x - 230, y - 230)
        pg.wait_for_timeout(500)
        assert miss.value.json()["label"] == 0 and _cells(pg) == cells - 1
        pg.keyboard.press("ControlOrMeta+z")
        pg.wait_for_timeout(500)
        assert _cells(pg) == cells


def test_volume_wider_than_a_texture(gpu_browser, viewer_server, tmp_path):
    """A graphics device holds 2048 voxels per axis: the view of a wider volume draws every
    2nd voxel along x, says so, and acts on the cells it shows. A volume the device refuses
    is reported."""
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path, (12, 64, 2304))[0]) as pg:
        x, y = _center(pg)
        pg.route("**/api/volume_raw/**", lambda route: route.continue_(url=route.request.url.split("&limit")[0]))
        pg.evaluate("window.__volumeMode.setMode('3d')")
        _status(pg, "cannot hold the volume")
        assert pg.evaluate("window.__volumeMode.getMode()") == "2d"
        pg.unroute("**/api/volume_raw/**")
        _show(pg, "3d")
        _status(pg, "1152 of 2304 voxels along X")
        pg.evaluate("window.__volumeMode.gpu().setCamera({ radius: 120 })")
        pg.wait_for_timeout(300)
        colored = _colored(pg)
        assert colored > 0.2
        before = pg.volume.current_mask_volume.copy()
        i, j, k = pg.evaluate("([x, y]) => window.__volumeMode.gpu().pickBrush(x, y).voxel", [x, y])
        _delete_at(pg, x, y)
        changed = before != pg.volume.current_mask_volume
        assert before[k, j, i] > 0 and np.unique(before[changed]).tolist() == [before[k, j, i]]
        assert _cells(pg) == np.unique(before).size - 2
        assert _colored(pg) < colored                       # (gone from the view as well)


def test_z_step_of_the_file(gpu_browser, viewer_server, tmp_path):
    """The 3D view stretches along z by the file's z step, which the View pane shows. The
    user can change it, and it stays with the volume."""
    path, _ = _write_cells(tmp_path, (12, 48, 48), imagej=True, resolution=(10, 10),
                           metadata={"axes": "ZYX", "spacing": 0.5, "unit": "um"})
    with _volume_page(gpu_browser, viewer_server, path) as pg:
        x, y = _center(pg)
        field = pg.locator("#zStepInput")
        depth = lambda: pg.evaluate("(({ min, max }) => (max[2] - min[2]) / 12)(window.__volumeMode.gpu()._box())")
        assert not field.is_visible()                       # (slices are not stretched)
        _show(pg, "3d")
        assert field.is_visible()
        assert float(field.input_value()) == depth() == 5
        # a click changes the cell under the cursor
        i, j, k = pg.evaluate("([x, y]) => window.__volumeMode.gpu().pickBrush(x, y).voxel", [x, y])
        before = pg.volume.current_mask_volume.copy()
        _delete_at(pg, x, y)
        assert np.unique(before[before != pg.volume.current_mask_volume]).tolist() == [before[k, j, i]]
        # typed, remembered, and cleared: the file's value again
        field.fill("2.5")
        field.press("Enter")
        assert depth() == 2.5
        pg.reload(wait_until="networkidle")
        pg.wait_for_function("window.__volumeMode && window.__volumeMode.gpu()")
        assert float(field.input_value()) == depth() == 2.5
        field.fill("")
        field.press("Enter")
        assert float(field.input_value()) == depth() == 5


def test_c_key_leaves_the_3d_view_alone(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        _show(pg, "3d")
        pg.wait_for_timeout(500)
        colored = _colored(pg)
        assert colored > 0.2
        for _ in range(3):
            pg.keyboard.press("c")
            pg.wait_for_timeout(200)
            assert _colored(pg) == pytest.approx(colored, abs=0.01)


def test_lost_graphics_device(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        x, y = _center(pg)
        _show(pg, "3d")
        _drag(pg, x, y, 80)
        pg.wait_for_timeout(300)
        colored, camera = _colored(pg), pg.evaluate("window.__volumeMode.gpu().getCamera()")
        lose = """async () => { const g = window.__volumeMode.gpu(); g.device.destroy();
                               for (let i = 0; i < 100 && window.__volumeMode.gpu() === g; i++) await new Promise((r) => setTimeout(r, 50));
                               return window.__volumeMode.gpu() !== g; }"""
        assert pg.evaluate(lose)
        pg.wait_for_function("window.__volumeMode.gpu()")
        pg.wait_for_timeout(500)
        assert pg.evaluate("window.__volumeMode.getMode()") == "3d"
        assert pg.evaluate("window.__volumeMode.gpu().getCamera()") == camera
        assert colored > 0.2 and _colored(pg) == pytest.approx(colored, abs=0.01)
        _delete_at(pg, x, y)
        assert _cells(pg) == 99
        # lost again right away: a new view does not help
        assert pg.evaluate(lose)
        _status(pg, "graphics device")
        assert pg.evaluate("window.__volumeMode.getMode()") == "2d"
        pg.click("#viewModePanel [data-view='3d']")
        pg.wait_for_function("window.__volumeMode.gpu()")


def test_3d_view_comes_back_after_the_graphics_process_ended(own_gpu_browser, viewer_server, tmp_path):
    with _volume_page(own_gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        _show(pg, "3d")
        colored = _colored(pg)
        pg.evaluate("window.firstView = window.__volumeMode.gpu()")
        own_gpu_browser.new_browser_cdp_session().send("Browser.crashGpuProcess")
        pg.wait_for_function("window.__volumeMode.gpu() && window.__volumeMode.gpu() !== window.firstView")
        pg.wait_for_timeout(500)
        assert pg.evaluate("window.__volumeMode.getMode()") == "3d"
        assert colored > 0.2 and _colored(pg) == pytest.approx(colored, abs=0.01)


def test_failed_3d_load_can_be_tried_again(gpu_browser, viewer_server, tmp_path):
    with _volume_page(gpu_browser, viewer_server, _write_cells(tmp_path)[0]) as pg:
        style = pg.evaluate("window.__viewerMaskDisplayMode()")
        pg.route("**/api/volume_raw/**", lambda route: route.fulfill(
            status=500, json={"ok": False, "error": "internal server error", "detail": "MemoryError: "}))
        pg.click("#viewModePanel [data-view='3d']")
        _status(pg, "MemoryError")
        assert pg.evaluate("window.__volumeMode.getMode()") == "2d"
        assert pg.evaluate("window.__viewerMaskDisplayMode()") == style
        pg.unroute("**/api/volume_raw/**")
        pg.click("#viewModePanel [data-view='3d']")
        pg.wait_for_function("window.__volumeMode.gpu()", timeout=5000)
        assert pg.evaluate("window.__volumeMode.getMode()") == "3d"
