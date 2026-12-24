"""The Save button writes the cell labels of an image or a volume to a file, in a real browser."""

from __future__ import annotations

import errno
import re

import imageio.v2 as imageio
import numpy as np
import pytest
import tifffile

from ocdkit.viewer.session import SESSION_MANAGER
from ocdkit.viewer.uploads import remove_uploads

from .test_label_modes_drawing import _click
from .test_state_save import _images, _open, _painted, _reload, _stroke, _wait_for_image, _wait_until_saved

NOTICE = "[data-notice='label-file']"
SIZE = 600


def _cells():
    labels = np.zeros((SIZE, SIZE), np.uint16)
    labels[100:200, 100:200], labels[100:200, 200:300], labels[400:500, 100:300] = 3, 900, 12
    return labels


def _notice(page):
    page.locator(NOTICE).wait_for(timeout=10000)
    return page.locator(NOTICE).inner_text()


def test_save_writes_the_cells_and_not_their_colors(page, tmp_path):
    _images(tmp_path, SIZE, names=("a",))
    imageio.imwrite(tmp_path / "a_masks.png", _cells())
    _open(page, tmp_path / "a.png")
    page.wait_for_function("() => nColorActive && maskValues.some((v) => v)")
    assert page.evaluate("() => maskValues.reduce((a, b) => Math.max(a, b))") <= 5
    page.locator("#labelValueInput").focus()   # a text field takes the other keys
    page.keyboard.press("ControlOrMeta+s")
    assert _notice(page) == "Saved 3 cells to a_masks_edited.tif."
    saved = tmp_path / "a_masks_edited.tif"
    assert page.locator(NOTICE).get_by_text("Saved 3 cells").get_attribute("data-tooltip") == str(saved)
    assert np.array_equal(tifffile.imread(saved), _cells())
    assert np.array_equal(imageio.imread(tmp_path / "a_masks.png"), _cells())

    # a stroke between the cells is a cell of its own, and the others keep their labels
    page.evaluate("() => { document.activeElement.blur(); applyCurrentLabel(4); }")
    _stroke(page)
    page.locator("#saveStateButton").click()
    page.get_by_text("Saved 4 cells").wait_for(timeout=10000)
    labels = tifffile.imread(saved)
    new = labels == 901
    assert new.any() and np.array_equal(np.where(new, 0, labels), np.where(new, 0, _cells()))
    page.locator(NOTICE).get_by_text("Saved 4 cells").hover()
    page.locator(".omni-tooltip.visible").get_by_text(str(saved)).wait_for()
    page.locator(NOTICE).wait_for(state="detached", timeout=10000)
    page.locator(".omni-tooltip.visible").wait_for(state="detached", timeout=2000)

    # the file is what a page without saved edits opens with
    _wait_until_saved(page)
    page.evaluate("() => ViewerState.clearSaved()")
    _reload(page, "a.png")
    page.wait_for_function("() => nColorInstanceMask && nColorInstanceMask.some((v) => v)")
    shown = page.evaluate("() => Array.from(nColorInstanceMask)")
    assert np.array_equal(np.reshape(shown, labels.shape), labels)


def test_another_image_in_the_window_brings_its_masks(page, tmp_path):
    _images(tmp_path, SIZE)
    tifffile.imwrite(tmp_path / "b_masks.tif", _cells())
    for name, cells in (("a.png", 0), ("b.png", 40000), ("a.png", 0)):
        _open(page, tmp_path / name)
        page.wait_for_function("(n) => maskValues.filter((v) => v).length === n", arg=cells, timeout=10000)
    _stroke(page)
    page.locator("#saveStateButton").click()
    assert _notice(page) == "Saved 1 cell to a_masks.tif."
    assert np.array_equal(tifffile.imread(tmp_path / "b_masks.tif"), _cells())


def test_save_downloads_the_labels_of_the_sample(page, tmp_path):
    _stroke(page)
    with page.expect_download() as download:
        page.locator("#saveStateButton").click()
    assert download.value.suggested_filename.endswith("_masks.tif")
    download.value.save_as(tmp_path / "labels.tif")
    painted = page.evaluate("() => maskValues.reduce((n, v) => n + (v ? 1 : 0), 0)")
    assert np.count_nonzero(tifffile.imread(tmp_path / "labels.tif")) == painted > 0
    text = _notice(page)
    assert "This image has no folder on the server. Downloaded 1 cell as" in text


def test_a_failed_save_says_why(page, tmp_path, monkeypatch):
    _images(tmp_path, SIZE, names=("a",))
    _open(page, tmp_path / "a.png")
    _stroke(page)
    write = SESSION_MANAGER._write_mask_atomic

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(SESSION_MANAGER, "_write_mask_atomic", full)
    page.locator("#saveStateButton").click()
    assert "The cells of a.png are not saved to a file (No space left on device" in _notice(page)
    monkeypatch.setattr(SESSION_MANAGER, "_write_mask_atomic", write)
    page.locator(NOTICE).get_by_role("button", name="Try again").click()
    page.get_by_text("Saved 1 cell to a_masks.tif.").wait_for(timeout=10000)


def _volume(folder):
    volume = np.random.default_rng(0).integers(0, 256, (8, 64, 70), np.uint8)
    tifffile.imwrite(folder / "v.tif", volume)
    return folder / "v.tif", np.zeros(volume.shape, np.uint8)


def test_save_of_a_volume_uses_the_labels_of_the_server(page, tmp_path):
    volume, labels = _volume(tmp_path)
    labels[2:6, 5:20, 5:20], labels[2:6, 50:60, 50:60] = 1, 2
    tifffile.imwrite(tmp_path / "v_masks.tif", labels)
    page.evaluate("(path) => ViewerFileNav.openImageByPath(path)", str(volume))
    page.wait_for_function("() => window.__viewerVolumeLabels && (window.__viewerVolumeLabels() || []).length",
                           timeout=20000)
    page.locator("#saveStateButton").click()
    assert _notice(page) == "Saved 2 cells to v_masks_edited.tif."
    assert np.array_equal(tifffile.imread(tmp_path / "v_masks_edited.tif"), labels)

    _stroke(page)
    page.keyboard.press("ControlOrMeta+s")          # at once: the page does not know the new cell yet
    page.get_by_text("Saved 3 cells to v_masks_edited.tif.").wait_for(timeout=10000)
    assert np.unique(tifffile.imread(tmp_path / "v_masks_edited.tif")).size == 4


def _upload(page, path):
    """Choose a file in the open dialog, as a user does."""
    with page.expect_file_chooser() as chooser:
        page.evaluate("() => { ViewerFileNav.selectImageFile(); }")
    chooser.value.set_files(path)
    _wait_for_image(page, path.name)


def _download(page, path):
    """The labels that Save sends to the browser."""
    with page.expect_download() as download:
        page.locator("#saveStateButton").click()
    assert download.value.suggested_filename == path.stem + "_masks.tif"
    saved = path.with_name("saved.tif")
    download.value.save_as(saved)
    return tifffile.imread(saved)


def test_save_downloads_the_labels_of_an_uploaded_volume(page, tmp_path):
    volume, labels = _volume(tmp_path)
    _upload(page, volume)
    page.wait_for_function("() => window.__volumeMode")
    _stroke(page)
    saved = _download(page, volume)
    assert saved.shape == labels.shape and np.unique(saved).size == 2
    assert _notice(page) == ("This image has no folder on the server. "
                             "Downloaded 1 cell as v_masks.tif.")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["saved.tif", "v.tif"]


def test_the_edits_on_an_upload_outlive_the_server(page, tmp_path):
    _images(tmp_path, SIZE)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _upload(page, a)
    _stroke(page)
    painted = _painted(page)
    _wait_until_saved(page)
    _upload(page, b)
    assert _painted(page) == 0
    _upload(page, a)
    assert _painted(page) == painted > 0

    remove_uploads()                                # what a restart of the server does
    SESSION_MANAGER._sessions.clear()
    assert np.count_nonzero(_download(page, a)) == painted
    _upload(page, a)
    assert _painted(page) == painted
    assert np.count_nonzero(_download(page, a)) == painted      # (the page goes on in the same session)
    _reload(page, a.name)
    assert _painted(page) == painted


def test_the_labels_of_an_uploaded_stack_outlive_the_server(page, tmp_path):
    volume, _ = _volume(tmp_path)
    _upload(page, volume)
    page.wait_for_function("() => window.__volumeMode")
    _stroke(page)
    page.evaluate("async () => { await window.__viewerVolumeEditsSent(); }")
    painted = _painted(page)
    SESSION_MANAGER.flush_all()                     # what a restart of the server does
    remove_uploads()
    SESSION_MANAGER._sessions.clear()
    page.reload(wait_until="networkidle")
    _upload(page, volume)
    page.wait_for_function("(count) => maskValues.filter((v) => v).length === count", arg=painted, timeout=10000)
    assert painted > 0


def test_earlier_uploads_stay_in_reach(page, tmp_path):
    _images(tmp_path, SIZE)
    for name in ("a.png", "b.png"):
        _upload(page, tmp_path / name)
    for key, name in (("w", "a.png"), ("s", "b.png")):
        page.keyboard.press(key)
        _wait_for_image(page, name)


def test_the_page_promises_no_edits_for_a_file_that_has_moved(page, tmp_path):
    """They belong to the file in its folder: a copy that the browser sends has none of them."""
    _images(tmp_path, SIZE, names=("a",))
    _open(page, tmp_path / "a.png")
    _stroke(page)
    _wait_until_saved(page)
    (tmp_path / "a.png").rename(tmp_path / "b.png")
    SESSION_MANAGER._sessions.clear()               # the server restarts
    page.reload(wait_until="networkidle")
    notice = page.locator(".viewer-notice")
    assert "could not open a.png again. Check that it is still in its folder." in notice.inner_text()
    assert "come back" not in notice.inner_text() and notice.get_by_role("button").count() == 1
    notice.get_by_role("button", name="Dismiss").click()
    assert notice.count() == 0


@pytest.mark.parametrize("stack", [False, True], ids=["image", "stack"])
def test_the_page_asks_for_an_upload_that_a_restart_has_removed(page, tmp_path, stack):
    if stack:
        path = _volume(tmp_path)[0]
    else:
        _images(tmp_path, SIZE, names=("a",))
        path = tmp_path / "a.png"
    notices = page.locator(".viewer-notice")
    _upload(page, path)
    assert notices.count() == 0
    remove_uploads()                                # what a restart of the server does
    SESSION_MANAGER._sessions.clear()
    for _ in range(2):                              # (it stays until the file is chosen)
        page.reload(wait_until="networkidle")
        assert page.evaluate("() => currentImageName") == "Sample Image"
        assert f"could not open {path.name} again. Choose the file once more" in notices.inner_text()
    with page.expect_file_chooser() as chooser:
        notices.get_by_role("button", name="Choose file").click()
    chooser.value.set_files(path)
    _wait_for_image(page, path.name)
    assert notices.count() == 0
    _reload(page, path.name)
    assert notices.count() == 0


@pytest.mark.parametrize("saved, colored, groups, cells", [
    ("0000 0000 0000", "0000 0000 0000", "1000 0100 0011", "1000 0100 0011"),   # one new cell, over corners
    ("1100 0022 0022", "1100 0011 0011", "1100 0011 0011", "1100 0022 0022"),   # two of one color meet in a corner
    ("1100 1122 0022", "1100 1111 0011", "1100 1111 0011", "1100 1122 0022"),   # or in an edge
    ("1100 1122 0022", "1100 1122 0022", "1100 1111 0011", "1100 1111 0011"),   # a fill makes them one
    ("1100 0000 0022", "1100 0000 0011", "1100 0010 0011", "1100 0010 0011"),   # or a stroke
    ("1100 1100 0022", "1100 1100 0022", "3300 3300 0022", "1100 1100 0022"),   # another color for a cell
    ("1111 1111 0000", "1111 1111 0000", "1133 1133 0000", "1122 1122 0000"),   # for a part of it
    ("1111 1111 0000", "1111 1111 0000", "2233 2233 0000", "1122 1122 0000"),   # one for each part
], ids=["new", "corner", "edge", "filled", "joined", "recolored", "divided", "divided-anew"])
def test_the_cells_behind_the_colors(page, saved, colored, groups, cells):
    def grid(text):
        return [int(digit) for digit in text.replace(" ", "")]

    assert page.evaluate("""(grids) => {
      const [now, labels, before] = grids.map((grid) => Uint32Array.from(grid));
      return Array.from(instanceLabelsFromGroups(now, labels, colorsOfCells(labels, before), 4, 3));
    }""", [grid(groups), grid(saved), grid(colored)]) == grid(cells)


@pytest.mark.parametrize("ncolor", [True, False], ids=["colors", "labels"])
def test_cells_merged_with_the_fill_tool_are_one_cell(page, tmp_path, ncolor):
    """In the file as on the page, also after an undo, a reload, and a save of an earlier version."""
    def fill(source, target):
        page.keyboard.press("i")
        _click(page, *source)
        page.keyboard.press("g")
        _click(page, *target)

    def saved(cells):
        file = tmp_path / "a_masks_edited.tif"
        old = file.stat().st_ino if file.exists() else None
        page.locator("#saveStateButton").click()
        for _ in range(100):                          # every save is a new file
            if file.exists() and file.stat().st_ino != old:
                break
            page.wait_for_timeout(100)
        page.get_by_text(f"Saved {cells} cells").wait_for(timeout=10000)
        return tifffile.imread(file)

    before = _cells()
    merged = np.where(before == 900, 3, before)
    _images(tmp_path, SIZE, names=("a",))
    imageio.imwrite(tmp_path / "a_masks.png", before)
    _open(page, tmp_path / "a.png")
    page.wait_for_function("() => nColorActive && maskValues.some((v) => v)")
    if not ncolor:
        page.keyboard.press("n")
        page.wait_for_function("() => !nColorActive")
    fill((150, 150), (250, 150))
    assert np.array_equal(saved(2), merged)
    page.keyboard.press("ControlOrMeta+z")
    assert np.array_equal(saved(3), before)
    page.keyboard.press("ControlOrMeta+Shift+z")
    _wait_until_saved(page)
    _reload(page, "a.png")
    assert np.array_equal(saved(2), merged)

    # the other color mode shows the same cells, there and back
    for _ in range(2):
        was_on = page.evaluate("() => nColorActive")
        page.keyboard.press("n")
        page.wait_for_function("(was) => nColorActive !== was", arg=was_on, timeout=10000)
        assert np.array_equal(saved(2), merged)

    if ncolor:   # an earlier version did not save the colors of the cells
        page.evaluate("() => { nColorCellColors = null; scheduleStateSave(); }")
        _wait_until_saved(page)
        _reload(page, "a.png")
        assert np.array_equal(saved(2), merged)


def test_cells_of_a_stack_merged_with_the_fill_tool_are_one_cell(page, tmp_path):
    volume, labels = _volume(tmp_path)
    labels[2:6, 10:30, 10:30], labels[2:6, 10:30, 30:50], labels[2:6, 40:60, 10:30] = 1, 2, 3
    tifffile.imwrite(tmp_path / "v_masks.tif", labels)
    page.evaluate("(path) => ViewerFileNav.openImageByPath(path)", str(volume))
    page.wait_for_function("() => window.__viewerVolumeLabels && (window.__viewerVolumeLabels() || []).length",
                           timeout=20000)
    page.wait_for_function("() => maskValues.some((v) => v)")
    page.keyboard.press("i")
    _click(page, 20, 20)
    page.keyboard.press("g")
    _click(page, 40, 20)
    page.locator("#saveStateButton").click()
    page.get_by_text("Saved 2 cells to v_masks_edited.tif.").wait_for(timeout=10000)
    saved = tifffile.imread(tmp_path / "v_masks_edited.tif")
    assert np.array_equal(saved, np.where(labels == 2, 1, labels))


@pytest.mark.parametrize("existing", [False, True])
def test_a_second_window_asks_before_it_replaces_the_file(page, tmp_path, existing):
    _images(tmp_path, SIZE, names=("a",))
    if existing:
        tifffile.imwrite(tmp_path / "a_masks.tif", _cells())
    saved = tmp_path / ("a_masks_edited.tif" if existing else "a_masks.tif")
    _open(page, tmp_path / "a.png")
    other = page.context.new_page()
    other.goto(page.url)
    for window, dy in ((page, 0), (other, 120)):
        _wait_for_image(window, "a.png")
        if existing:
            window.wait_for_function("() => maskValues.some((v) => v)")
        _stroke(window, dy)
    for _ in range(2):                           # a window can save again and again
        page.locator("#saveStateButton").click()
    assert "Saved" in _notice(page)
    _stroke(page, -120)
    page.locator("#saveStateButton").click()
    page.locator(NOTICE).get_by_text(f"Saved {5 if existing else 2} cells").wait_for(timeout=10000)
    first = tifffile.imread(saved)

    other.locator("#saveStateButton").click()
    text = _notice(other)
    assert f"{saved.name} has been changed since, for example in another window" in text
    assert np.array_equal(tifffile.imread(saved), first)
    other.locator(NOTICE).get_by_role("button", name="Save anyway").click()
    other.locator(NOTICE).get_by_text(re.compile(r"Saved \d")).wait_for(timeout=10000)
    assert not np.array_equal(tifffile.imread(saved), first)
    page.locator("#saveStateButton").click()     # and now it is this window that has to ask
    page.locator(NOTICE).get_by_role("button", name="Save anyway").wait_for(timeout=10000)
    page.locator(NOTICE).get_by_role("button", name="Dismiss").click()
    other.close()
