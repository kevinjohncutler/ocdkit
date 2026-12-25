"""Edits and segmentations of a volume over a slow connection, and with a second image opened
in the same session: each has to reach the stack it was made on, in the order it was made,
nothing may replace the labels under a stroke, and a failed save has to be shown."""
from __future__ import annotations

import contextlib
import time

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from ocdkit.viewer.session import SESSION_MANAGER

from .test_state_save import _stroke

NOTICE = "[data-notice='label-file']"
SHAPE = (6, 40, 50)
STROKE = "window.__onViewerStroke([1000, 1001, 1002], [3])"
# (in the page: requests that are made while Playwright takes back a route can hang)
ONE_IMAGE_FAILS = """() => {
    const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
    let failed = false;
    Object.defineProperty(HTMLImageElement.prototype, 'src', { ...src, set(url) {
        const fail = !failed && String(url).includes('/api/volume_slice/');
        failed = failed || fail;
        src.set.call(this, fail ? '/api/no_such_image.png' : url);
    } }); }"""
ONE_MASK_FAILS = """(() => {
    const send = window.fetch;
    let failed = false;
    window.fetch = (url, init) => {
        if (failed || !String(url).includes('/api/mask_slice/')) return send(url, init);
        failed = true;
        return Promise.reject(new TypeError('Failed to fetch'));
    }; })()"""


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


def _slow(pg, path, ms=400):
    """Requests to ``path`` take a while to reach the server, as over a slow line."""
    pg.evaluate("""([path, ms]) => {
        const send = window.fetch;
        window.fetch = async (url, init) => {
            if (String(url).includes('/api/' + path)) await new Promise((r) => setTimeout(r, ms));
            return send(url, init);
        }; }""", [path, ms])


@contextlib.contextmanager
def _writes_fail(monkeypatch, *error):
    def fail(*args, **kwargs):
        raise OSError(*error or (28, "No space left on device"))

    with monkeypatch.context() as patch:
        patch.setattr(SESSION_MANAGER, "_write_mask_atomic", fail)
        yield


def _segmentable(folder):
    """A stack whose rows 4 to 9 are one bright bar on every slice."""
    data = np.random.default_rng(0).integers(0, 50, SHAPE).astype(np.uint16)
    data[:, 4:10] = 3000
    tifffile.imwrite(folder / "bars.tif", data)
    return folder / "bars.tif"


def _rows(labels):
    """The rows of a slice that have labels, as (first, last)."""
    rows = np.flatnonzero(np.any(labels, axis=1))
    return (int(rows[0]), int(rows[-1])) if rows.size else None


def _shown(pg):
    return np.reshape(pg.evaluate("Array.from(maskValues)"), SHAPE[1:])


def _segmented(pg):
    pg.wait_for_function("() => !isSegmenting && document.getElementById('segmentStatus').textContent", timeout=20000)
    assert pg.evaluate("document.getElementById('segmentStatus').textContent") == "Segmentation complete."


@pytest.mark.parametrize("masks", [True, False], ids=["masks", "no masks yet"])
def test_an_undo_waits_for_the_stroke_before_it(page, viewer_server, tmp_path, masks):
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks))
    _slow(page, "paint_sphere/")
    page.evaluate(STROKE + "; undo()")
    page.wait_for_timeout(1500)
    assert np.count_nonzero(state.current_mask_volume) == (6 * 36 if masks else 0)
    assert np.count_nonzero(page.evaluate("Array.from(maskValues)")) == (36 if masks else 0)
    assert SESSION_MANAGER.can_redo(state) and not SESSION_MANAGER.can_undo(state)


def _buttons(pg):
    """Whether Undo and Redo can be pressed."""
    return pg.evaluate("[!undoButton.disabled, !redoButton.disabled]")


def test_a_refused_first_stroke_leaves_nothing_to_undo(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    page.route("**/api/paint_sphere/**", lambda route: route.abort())
    page.evaluate("applyCurrentLabel(3)")
    _stroke(page)
    page.wait_for_function("document.getElementById('volumeStatus').textContent.includes('not saved')")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    assert _buttons(page) == [False, False] and not _shown(page).any()
    page.evaluate("undo(); redo()")                            # (their keys work also then)
    page.wait_for_timeout(500)
    assert _buttons(page) == [False, False] and not _shown(page).any()
    assert state.current_mask_volume is None


def test_undo_is_there_after_a_reload(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate(STROKE + "; " + STROKE.replace("1000", "990") + "; undo()")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.reload(wait_until="networkidle")
    assert _buttons(page) == [True, True]
    page.locator("#undoButton").click()
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    assert _buttons(page) == [False, True]
    assert np.count_nonzero(state.current_mask_volume) == 6 * 36


def test_labels_from_a_file_have_nothing_to_undo(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate(STROKE)
    page.wait_for_function("!undoButton.disabled")
    state.undo_stack = None                                    # what a mask file from the dialog does
    page.locator("#loadMasksButton").click()
    page.wait_for_function("undoButton.disabled", timeout=5000)


def _clear(pg, **click):
    """Press Clear and agree. Returns what the dialog said."""
    pg.locator("#clearMasksButton").click(**click)
    said = pg.locator(".omni-confirm-message").inner_text(timeout=5000)
    pg.locator(".omni-confirm-primary").click()
    pg.evaluate("() => window.__viewerVolumeEditsSent()")
    pg.wait_for_timeout(300)
    return said


@pytest.mark.parametrize("axis", [0, 1, 2], ids="ZYX")
def test_clear_all_masks_clears_the_whole_stack(page, viewer_server, tmp_path, axis):
    """Also from a slice without labels, as the one in the middle of the X axis is."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate(STROKE)
    page.evaluate("(axis) => window.__viewerVolumeEditsSent().then(() => window.__volumeMode.setAxis(axis))", axis)
    page.wait_for_timeout(500)
    labels = state.current_mask_volume.copy()
    shown = np.take(labels, page.evaluate("window.__volumeMode.getSlice()"), axis).ravel() > 0
    assert np.array_equal(page.evaluate("Array.from(maskValues, (v) => v > 0)"), shown)

    assert "the whole stack" in _clear(page)
    assert not state.current_mask_volume.any() and not any(page.evaluate("Array.from(maskValues)"))
    assert _buttons(page) == [True, False]
    assert SESSION_MANAGER.flush_autosave(state)
    assert not tifffile.imread(tmp_path / "a_masks_edited.tif").any()

    page.locator("#undoButton").click()
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    assert np.array_equal(state.current_mask_volume, labels)
    assert np.array_equal(page.evaluate("Array.from(maskValues, (v) => v > 0)"), shown)
    assert _buttons(page) == [True, True]                      # (the stroke before it is still a step)


def test_clear_all_masks_takes_its_turn_among_the_edits(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    _slow(page, "paint_sphere/")
    first, then = np.s_[3, 20, :3], np.s_[3, 19, 40:43]
    page.evaluate(f"{STROKE}; promptClearMasks({{ skipConfirm: true }}); {STROKE.replace('100', '99')}")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    labels = state.current_mask_volume
    assert np.count_nonzero(labels) == 3 and labels[then].all()
    page.evaluate("undo(); undo()")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    labels = state.current_mask_volume
    assert np.count_nonzero(labels) == 6 * 36 + 3 and labels[first].all()


def test_clear_all_masks_says_when_undo_cannot_keep_them(page, viewer_server, tmp_path, monkeypatch):
    """Also when the dialog is skipped otherwise. Nothing is lost before the user agrees."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate(STROKE)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    labels = state.current_mask_volume.copy()
    monkeypatch.setattr(SESSION_MANAGER, "UNDO_BYTES", 100)
    page.locator("#clearMasksButton").click(modifiers=["ControlOrMeta"])
    page.locator(".omni-confirm-button", has_text="Cancel").click(timeout=5000)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    assert np.array_equal(state.current_mask_volume, labels) and len(state.undo_stack) == 1

    assert "until your next edit" in _clear(page, modifiers=["ControlOrMeta"])
    assert not state.current_mask_volume.any()
    page.evaluate("undo()")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    assert np.array_equal(state.current_mask_volume, labels)


def test_opening_another_stack_waits_for_the_strokes(page, viewer_server, tmp_path):
    a, b = (_stack(tmp_path, name) for name in "ab")
    state = _open(page, viewer_server, a)
    _slow(page, "paint_sphere/")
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


def test_segment_waits_for_the_stroke_before_it_and_an_undo_for_segment(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _segmentable(tmp_path))
    z = page.evaluate("window.__volumeMode.getSlice()")
    _slow(page, "paint_sphere/")
    page.evaluate(STROKE + "; runSegmentation()")
    _segmented(page)
    assert _rows(state.current_mask_volume[z]) == (4, 9)       # the stroke in row 20 is replaced
    _slow(page, "segment")
    page.evaluate("() => { runSegmentation(); undo(); undo(); }")
    _segmented(page)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    assert _rows(state.current_mask_volume[z]) == (20, 20)     # both segmentations are taken back
    assert SESSION_MANAGER.can_undo(state)


def test_segment_takes_the_slice_it_was_asked_for(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _segmentable(tmp_path))
    page.evaluate("window.__volumeMode.showSlice(2)")
    _slow(page, "paint_sphere/")
    page.evaluate(STROKE + "; runSegmentation(); window.__volumeMode.showSlice(4)")
    _segmented(page)
    assert [z for z in range(6) if state.current_mask_volume[z].any()] == [2]


@pytest.mark.parametrize("mode", ["shuffle", "sequential"])
@pytest.mark.parametrize("during", [True, False], ids=["during", "after"])
def test_the_chosen_label_stays_a_cell_of_its_own(page, viewer_server, tmp_path, mode, during):
    """The next free label is chosen, and a stroke with it is made on another slice during or
    after a segmentation: it does not join a cell that this finds."""
    state = _open(page, viewer_server, _segmentable(tmp_path))
    page.click(f"#labelColorMode [data-mode='{mode}']")
    page.wait_for_function("!nColorActive")
    page.evaluate("setBrushDiameter(1); applyCurrentLabel(window.__viewerVolumeNextLabel())")
    show = "(z) => window.__volumeMode.showSlice(z)"
    if during:
        _slow(page, "segment", 1500)
    page.evaluate(show, 4)
    page.evaluate("() => { runSegmentation(); }")
    if not during:
        _segmented(page)
    page.evaluate(show, 1)
    assert page.evaluate("isSegmenting") == during
    _stroke(page, page.evaluate("-14 * viewState.scale"))       # over the rows of the bar on slice 4
    _segmented(page)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    stroke, bar = (np.unique(state.current_mask_volume[z]).tolist() for z in (1, 4))
    assert stroke == [0, 1] and bar == [0, 2]
    page.evaluate(show, 4)
    page.evaluate("() => runSegmentation()")
    assert page.evaluate("currentLabel") == 1


def test_a_late_slice_does_not_move_the_strokes_on_another_axis(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    before = state.current_mask_volume.copy()
    _slow(page, "mask_slice/")
    page.evaluate("() => { window.__volumeMode.showSlice(4); document.querySelector('[data-axis=\"1\"]').click(); }")
    page.wait_for_timeout(1500)
    assert page.evaluate("[window.__volumeMode.getSlice(), imgHeight, imgWidth]") == [20, 6, 50]
    page.evaluate("window.__onViewerStroke([100, 101, 102], [3])")
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    assert np.argwhere(state.current_mask_volume != before).tolist() == [[2, 20, x] for x in range(3)]


def _late_slice(monkeypatch, *late):
    """The image of the slice ``(z, axis)`` takes a while."""
    def slow(encode):
        def encode_late(state, z, axis=0):
            if (z, axis) == late:
                time.sleep(0.8)
            return encode(state, z, axis)
        return encode_late

    for name in ("encode_slice_png", "encode_slice_raw"):
        monkeypatch.setattr(SESSION_MANAGER, name, slow(getattr(SESSION_MANAGER, name)))


def test_a_stroke_while_the_page_goes_back_to_its_slice(page, viewer_server, tmp_path, monkeypatch):
    """A page shows the slice of the server until the one that it had shown before is there."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    page.evaluate("window.__volumeMode.showSlice(1)")
    page.wait_for_timeout(300)
    state.volume_slice = 3                                     # what a restart of the server does
    _late_slice(monkeypatch, 1, 0)
    page.reload(wait_until="commit")
    page.wait_for_function("() => window.__volumeMode")
    page.evaluate(STROKE)
    page.wait_for_timeout(1500)
    assert page.evaluate("window.__volumeMode.getSlice()") == 1
    assert [z for z in range(6) if state.current_mask_volume[z].any()] == [3]


def test_the_slice_chosen_while_another_axis_loads_is_shown(page, viewer_server, tmp_path, monkeypatch):
    _late_slice(monkeypatch, 20, 1)                            # the first slice of that axis
    state = _open(page, viewer_server, _segmentable(tmp_path))
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.evaluate("window.__volumeMode.showSlice(6)")
    page.wait_for_timeout(1500)
    pixels = "() => Array.from(sourceU16)"
    shown = page.evaluate(pixels)
    assert shown == state.source_u16[:, 6].ravel().tolist()
    page.evaluate("window.__volumeMode.showSlice(6)")
    page.wait_for_timeout(300)
    assert shown == page.evaluate(pixels)
    page.evaluate("window.__volumeMode.showSlice(20)")
    page.wait_for_timeout(1500)
    assert shown != page.evaluate(pixels)


def test_the_image_that_the_page_opens_with_does_not_cover_a_slice(page, viewer_server, tmp_path):
    """It comes late, and the slice that the page had shown before does not get ahead of it."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    page.evaluate("window.__volumeMode.showSlice(1)")
    page.wait_for_timeout(300)
    page.add_init_script("""Object.defineProperty(HTMLImageElement.prototype, 'onload', { set(act) {
        this.addEventListener('load', (e) => setTimeout(() => act.call(this, e), this.src.startsWith('data:') ? 800 : 0));
    } })""")
    page.reload(wait_until="commit")
    page.wait_for_function("() => window.__volumeMode")
    page.wait_for_timeout(2000)
    assert page.evaluate("Array.from(sourceU16)") == state.source_u16[1].ravel().tolist()
    page.evaluate(STROKE)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    assert [z for z in range(6) if state.current_mask_volume[z].any()] == [1]


def _shows(page, state, axis, z):
    """The page shows slice ``z`` along ``axis``, with its labels."""
    image, labels = page.evaluate("[Array.from(sourceU16), Array.from(window.__viewerGetMask(), (v) => +(v > 0))]")
    assert image == state.source_u16.take(z, axis).ravel().tolist()
    assert labels == (state.current_mask_volume.take(z, axis) > 0).astype(int).ravel().tolist()


def test_slices_load_after_the_axis_changes_twice(page, viewer_server, tmp_path):
    """The second change comes while a slice waits for the image of the first."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate("""() => {
        const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
        Object.defineProperty(HTMLImageElement.prototype, 'src', { ...src, set(url) {
            setTimeout(() => src.set.call(this, url), 500);
        } }); }""")
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.evaluate("void window.__volumeMode.showSlice(6)")
    page.wait_for_timeout(200)
    page.evaluate("document.querySelector('[data-axis=\"2\"]').click()")
    page.wait_for_timeout(1200)
    page.evaluate("void window.__volumeMode.showSlice(5)")
    page.wait_for_timeout(800)
    _shows(page, state, 2, 5)


def test_slices_load_after_the_image_of_an_axis_failed(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate(ONE_IMAGE_FAILS)
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.wait_for_timeout(500)
    page.evaluate("void window.__volumeMode.showSlice(6)")
    page.wait_for_timeout(800)
    _shows(page, state, 1, 6)


def test_a_slice_whose_labels_do_not_come_is_not_shown_without_them(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    for z in (1, 2):
        page.evaluate("(z) => window.__volumeMode.showSlice(z)", z)
    page.context.set_offline(True)
    page.evaluate("void window.__volumeMode.showSlice(1)")          # (its image is still in the page)
    page.wait_for_timeout(600)
    _shows(page, state, 0, 2)
    assert page.evaluate("window.__viewerVolumeSlice().volumeSlice") == 2
    page.get_by_text("Slice 2 did not load: slice 3 is still shown").wait_for()
    page.context.set_offline(False)
    page.evaluate("window.__volumeMode.showSlice(1)")
    _shows(page, state, 0, 1)


@pytest.mark.parametrize("path, axis", [("volume_slice_raw", 0), ("mask_slice", 0), ("volume_slice_raw", 1)])
def test_a_request_without_an_answer_does_not_stop_the_slices(page, viewer_server, tmp_path, path, axis):
    """The first request for a slice, or for the image of another axis, hangs."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate("""(path) => {
        const send = window.fetch;
        let hung = false;
        window.fetch = (url, init) => {
            if (hung || !String(url).includes('/api/' + path)) return send(url, init);
            hung = true;
            return new Promise((r) => setTimeout(() => r(send(url, init)), 7000));
        }; }""", path)
    if axis:
        page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.evaluate("void window.__volumeMode.showSlice(1)")
    page.wait_for_timeout(300)
    page.evaluate("void window.__volumeMode.showSlice(5)")
    page.wait_for_timeout(4500)
    _shows(page, state, axis, 5)
    page.wait_for_timeout(3500)                             # the late answer does not cover it
    _shows(page, state, axis, 5)
    assert page.evaluate("window.__viewerVolumeSlice().volumeSlice") == 5


def test_slow_slices_are_drawn_while_stepping(page, viewer_server, tmp_path):
    """Each takes longer than the next one waits for it."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    _slow(page, "volume_slice_raw", 3600)
    page.evaluate("""() => {
        window.__drawn = [];
        const set = window.__viewerSetSliceRaw;
        window.__viewerSetSliceRaw = (...a) => { window.__drawn.push(window.__volumeMode.getSlice()); return set(...a); };
    }""")
    for z in (0, 1, 2, 0, 1, 2, 0):                         # (4 and 5 were read ahead)
        page.evaluate("(z) => void window.__volumeMode.showSlice(z)", z)
        page.wait_for_timeout(1000)
    assert page.evaluate("window.__drawn.length") >= 1
    page.wait_for_function("(first) => sourceU16[0] === first", arg=int(state.source_u16[0, 0, 0]), timeout=20000)
    assert page.evaluate("Array.from(sourceU16)") == state.source_u16[0].ravel().tolist()


@pytest.mark.parametrize("late", ["png", "values"])
def test_a_late_image_does_not_move_a_stroke(page, viewer_server, tmp_path, late):
    """The image of an axis comes while the user paints on a slice that did not wait for it."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    page.evaluate("""(late) => {
        const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src'), send = window.fetch;
        let first = true;
        const wait = (what) => (what === late && first ? (first = false, 5500) : 0);
        Object.defineProperty(HTMLImageElement.prototype, 'src', { ...src, set(url) {
            setTimeout(() => src.set.call(this, url), wait('png'));
        } });
        window.fetch = async (url, init) => {
            if (String(url).includes('/api/volume_slice_raw')) await new Promise((r) => setTimeout(r, wait('values')));
            return send(url, init);
        }; }""", late)
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.evaluate("void window.__volumeMode.showSlice(4)")
    page.wait_for_timeout(300)
    page.evaluate("void window.__volumeMode.showSlice(5)")
    page.wait_for_timeout(4000)
    assert page.evaluate("Array.from(sourceU16)") == state.source_u16[:, 5].ravel().tolist()
    page.evaluate("isPainting = true")
    page.wait_for_timeout(2500)                             # (the image has come)
    page.evaluate("() => { window.__onViewerStroke([100, 101, 102], [3]); isPainting = false; }")
    page.wait_for_timeout(1500)
    assert np.flatnonzero(state.current_mask_volume.any((0, 2))).tolist() == [5]
    _shows(page, state, 1, 5)


def test_nothing_is_edited_until_the_new_axis_is_on_screen(page, viewer_server, tmp_path):
    """The picture of the old axis stays until the new one comes."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    before = state.current_mask_volume.copy()
    page.evaluate("""() => {
        const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
        Object.defineProperty(HTMLImageElement.prototype, 'src', { ...src, set(url) {
            setTimeout(() => src.set.call(this, url), 3000);
        } }); }""")
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.wait_for_timeout(200)
    _stroke(page)
    page.get_by_text("The slice for this axis has not loaded yet").wait_for()
    page.evaluate("() => { floodFill({ x: 5, y: 5 }); pickColor({ x: 5, y: 5 }); runSegmentation(); }")
    page.get_by_text("Segmentation failed: The slice for this axis has not loaded yet").wait_for(state="attached")
    page.wait_for_timeout(500)
    assert (state.current_mask_volume == before).all()
    page.wait_for_function("!window.__viewerSliceMissing() && sourceU16.length === 300 && window.__viewerMaskApplied === false")
    _shows(page, state, 1, SHAPE[1] // 2)
    page.evaluate(STROKE.replace("1000, 1001, 1002", "100, 101, 102"))
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    changed = np.flatnonzero((state.current_mask_volume != before).any((0, 2)))
    assert changed.tolist() == [SHAPE[1] // 2]


AXIS_1 = "document.querySelector('[data-axis=\"1\"]').click()"
AXIS_1_SHOWN = "window.__volumeMode.getAxis() === 1 && !window.__viewerSliceMissing()"


def test_a_failed_image_of_an_axis_is_loaded_again(page, viewer_server, tmp_path):
    """As if it had not failed: fitted to the window too."""
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    views = []
    for fail in (False, True):
        page.evaluate("document.querySelector('[data-axis=\"0\"]').click()")
        page.wait_for_function("window.__volumeMode.getAxis() === 0 && !window.__viewerSliceMissing()")
        page.evaluate("viewState.scale *= 5")
        if fail:
            page.evaluate(ONE_IMAGE_FAILS)
        page.evaluate(AXIS_1)
        page.wait_for_function(AXIS_1_SHOWN, timeout=10000)
        page.wait_for_function("window.__viewerMaskApplied === false")          # (this slice has no labels)
        _shows(page, state, 1, SHAPE[1] // 2)
        views.append(page.evaluate("[viewState.scale, viewState.offsetX, viewState.offsetY]"))
    assert views[0] == pytest.approx(views[1])


@pytest.mark.parametrize("again", [AXIS_1, "void window.__volumeMode.showSlice(5)"])
def test_an_axis_that_did_not_load_can_be_chosen_again(page, viewer_server, tmp_path, again):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate("""() => {
        const src = Object.getOwnPropertyDescriptor(HTMLImageElement.prototype, 'src');
        window.__fail = true;
        Object.defineProperty(HTMLImageElement.prototype, 'src', { ...src, set(url) {
            src.set.call(this, window.__fail ? '/api/no_such_image.png' : url);
        } }); }""")
    page.evaluate(AXIS_1)
    page.get_by_text("The slice for this axis did not load").wait_for()
    assert page.evaluate("window.__viewerSliceMissing()")
    page.evaluate("window.__fail = false")
    page.evaluate(again)
    z = SHAPE[1] // 2 if again == AXIS_1 else 5
    page.wait_for_function(AXIS_1_SHOWN + f" && window.__viewerVolumeSlice().volumeSlice === {z}", timeout=10000)
    page.wait_for_function("(any) => Boolean(window.__viewerMaskApplied) === any", arg=bool(state.current_mask_volume[:, z].any()))
    _shows(page, state, 1, z)


def test_a_late_image_is_the_picture_that_it_says(page, viewer_server, tmp_path):
    """Without 16-bit values another slice takes the place of its pixels meanwhile."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    page.evaluate("""() => {
        const send = window.fetch;
        let first = true;
        window.fetch = async (url, init) => {
            if (!String(url).includes('/api/volume_slice_raw')) return send(url, init);
            const ms = first ? 5000 : 0;
            first = false;
            await new Promise((r) => setTimeout(r, ms));
            return new Response('', { status: 503 });
        };
        const ready = window.__onViewerImageReady;
        window.__onViewerImageReady = () => {
            window.__late = Array.from(originalImageData.data).filter((v, i) => i % 4 === 0);
            ready();
        }; }""")
    page.evaluate("document.querySelector('[data-axis=\"1\"]').click()")
    page.evaluate("void window.__volumeMode.showSlice(4)")
    page.wait_for_timeout(300)
    page.evaluate("void window.__volumeMode.showSlice(5)")
    page.wait_for_function("window.__late", timeout=15000)
    assert page.evaluate("window.__late") == state.current_volume[:, SHAPE[1] // 2].ravel().tolist()


def test_the_opening_slice_has_labels_when_the_saved_one_fails(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate("window.__volumeMode.showSlice(1)")
    page.wait_for_timeout(500)
    page.add_init_script(ONE_MASK_FAILS)
    page.reload(wait_until="networkidle")
    page.get_by_text("did not load").wait_for(state="attached")
    page.wait_for_function("window.__viewerMaskApplied", timeout=5000)
    z = page.evaluate("window.__viewerVolumeSlice().volumeSlice")
    labels = page.evaluate("Array.from(window.__viewerGetMask(), (v) => +(v > 0))")
    assert z != 1 and labels == state.current_mask_volume[z].ravel().tolist()


def test_segment_works_on_the_slice_on_screen(page, viewer_server, tmp_path):
    """Not on one that is asked for and has not come."""
    _open(page, viewer_server, _stack(tmp_path, "a"))
    page.evaluate("window.__volumeMode.showSlice(2)")
    _slow(page, "mask_slice")
    page.evaluate("void window.__volumeMode.showSlice(4)")
    assert page.evaluate("window.__viewerVolumeSlice().volumeSlice") == 2
    page.wait_for_timeout(1000)
    assert page.evaluate("window.__viewerVolumeSlice().volumeSlice") == 4


def test_the_affinity_lines_stay_after_a_stroke(page, viewer_server, tmp_path):
    _open(page, viewer_server, _stack(tmp_path, "a"))
    page.wait_for_timeout(500)
    seen = page.evaluate("""async (stroke) => {
        viewState.scale = 40;
        draw();
        await new Promise((r) => setTimeout(r, 400));
        const seen = [Boolean(affinityGraphInfo.segments)];
        (0, eval)(stroke);
        const t0 = performance.now();
        while (performance.now() - t0 < 700) {
            await new Promise(requestAnimationFrame);
            seen.push(Boolean(affinityGraphInfo && affinityGraphInfo.segments));
        }
        return seen; }""", STROKE)
    assert all(seen)


def test_another_stack_does_not_wait_for_a_segmentation(page, viewer_server, tmp_path):
    state = _open(page, viewer_server, _segmentable(tmp_path))
    dialogs = []
    page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.accept()))
    _slow(page, "segment", 60000)
    page.evaluate("() => { " + STROKE + "; runSegmentation(); }")
    with page.expect_navigation(wait_until="networkidle", timeout=10000):
        page.evaluate("(path) => { ViewerFileNav.openImageByPath(path); }", str(_stack(tmp_path, "b")))
    assert state.current_path == tmp_path / "b.tif" and not dialogs
    assert np.count_nonzero(tifffile.imread(tmp_path / "bars_masks_edited.tif")) == 3


def test_the_page_says_what_the_next_image_waits_for(page, viewer_server, tmp_path):
    """A stroke after Segment goes to the server after it, and the next image after both."""
    _open(page, viewer_server, _segmentable(tmp_path))
    other = str(_stack(tmp_path, "b"))
    _slow(page, "segment", 2000)
    status = page.locator("#volumeStatus")
    with page.expect_navigation(wait_until="networkidle", timeout=20000):
        page.evaluate("(path) => { runSegmentation(); " + STROKE + "; ViewerFileNav.openImageByPath(path); }", other)
        page.wait_for_function("document.getElementById('volumeStatus').classList.contains('visible')", timeout=1500)
        assert status.inner_text() == "The next image opens when the segmentation and your edits are done"
    assert np.count_nonzero(tifffile.imread(tmp_path / "bars_masks_edited.tif")) > 3

    _slow(page, "paint_sphere/", 1000)                         # a slow line, and an image that is not there
    page.evaluate("() => { " + STROKE + "; ViewerFileNav.openImageByPath('/no/such/image.tif'); }")
    page.wait_for_function("document.getElementById('volumeStatus').classList.contains('visible')", timeout=900)
    assert status.inner_text() == "The next image opens when your edits are done"
    page.wait_for_function("!document.getElementById('volumeStatus').classList.contains('visible')", timeout=5000)


@pytest.mark.parametrize("leaves", [False, True], ids=["on the image", "past the image"])
def test_no_answer_replaces_the_slice_under_a_stroke(page, viewer_server, tmp_path, leaves):
    """Strokes are held with the mouse while the slice is segmented: a stroke stays what it
    was, and the cells show once it has ended, also if it touched nothing."""
    state = _open(page, viewer_server, _segmentable(tmp_path))
    z = page.evaluate("window.__volumeMode.getSlice()")
    box = page.evaluate("""() => {
        const { left, top } = canvas.getBoundingClientRect();
        const at = (x, y) => { const p = imageToScreen({ x, y }); return [left + p.x, top + p.y]; };
        return { past: at(25, -3), empty: at(25, 25), cell: at(25, 6) }; }""")
    _slow(page, "segment")
    page.evaluate("() => { setBrushDiameter(1); applyCurrentLabel(2); runSegmentation(); }")
    page.mouse.move(*box["past" if leaves else "empty"])
    page.mouse.down()
    page.wait_for_timeout(1000)                                # (the answer is there after 0.4 s)
    assert page.evaluate("isPainting")
    assert _rows(_shown(page)) == (None if leaves else (25, 25))
    if not leaves:
        page.mouse.move(*box["cell"], steps=8)
        page.keyboard.press("ArrowUp")                         # the stroke stays on its slice
    page.mouse.up()
    _segmented(page)
    page.wait_for_timeout(500)
    labels = state.current_mask_volume[z]
    assert labels[4:10].all() and _rows(labels) == (4, 9 if leaves else 25)
    assert [i for i in range(6) if state.current_mask_volume[i].any()] == [z]
    page.evaluate("(z) => window.__volumeMode.showSlice(z)", z)
    assert np.array_equal(_shown(page) > 0, labels > 0)


@pytest.mark.parametrize("edit, cells", [(STROKE, 2), ("promptClearMasks({ skipConfirm: true })", 0)],
                         ids=["stroke", "clear"])
def test_a_failed_save_of_the_last_edit_is_shown(page, viewer_server, tmp_path, monkeypatch, edit, cells):
    _open(page, viewer_server, _stack(tmp_path, "a"))
    saved = tmp_path / "a_masks_edited.tif"
    with _writes_fail(monkeypatch):
        page.evaluate(edit)
        page.locator(NOTICE).get_by_text("No space left on device").wait_for(timeout=6000)
    page.locator(NOTICE).get_by_role("button", name="Try again").click()
    page.get_by_text(f"Saved {cells} cells to a_masks_edited.tif.").wait_for()
    assert np.count_nonzero(tifffile.imread(saved)) == (6 * 36 + 3 if cells else 0)


def test_a_segmentation_that_is_not_on_disk_is_shown(page, viewer_server, tmp_path, monkeypatch):
    _open(page, viewer_server, _segmentable(tmp_path))
    with _writes_fail(monkeypatch):
        page.evaluate("() => runSegmentation()")
        page.locator(NOTICE).get_by_text("No space left on device").wait_for(timeout=6000)


def test_a_stack_has_one_notice_about_its_file(page, viewer_server, tmp_path, monkeypatch):
    _open(page, viewer_server, _stack(tmp_path, "a"))
    notices = page.locator(".viewer-notice")
    with _writes_fail(monkeypatch):
        page.evaluate(STROKE)
        notices.get_by_text("No space left on device").wait_for(timeout=6000)
        page.locator("#saveStateButton").click()
        page.wait_for_timeout(500)
        assert "The cells of a.tif are not saved to a file" in notices.inner_text()     # (there is one)
    page.evaluate("undo()")                                    # the next edit saves the file
    notices.wait_for(state="detached", timeout=6000)
    page.locator("#saveStateButton").click()
    page.get_by_text("Saved 1 cell to a_masks_edited.tif.").wait_for()


def test_a_stack_in_a_folder_that_cannot_be_written_is_downloaded(page, viewer_server, tmp_path, monkeypatch):
    _open(page, viewer_server, _stack(tmp_path, "a"))
    with _writes_fail(monkeypatch, 13, "Permission denied"):
        page.evaluate(STROKE)
        page.locator(NOTICE).get_by_text("Permission denied").wait_for(timeout=6000)
        with page.expect_download() as download:
            page.locator(NOTICE).get_by_role("button", name="Try again").click()
        download.value.save_as(tmp_path / "saved.tif")
        page.wait_for_timeout(2500)                            # (the notice does not come back by itself)
        assert "Downloaded 2 cells as a_masks_edited.tif." in page.locator(NOTICE).inner_text()
    assert np.count_nonzero(tifffile.imread(tmp_path / "saved.tif")) == 6 * 36 + 3


def test_the_cells_of_another_window_are_not_replaced(page, viewer_server, tmp_path):
    """The second window to edit a stack is told so, and gets its labels as a download."""
    path = _stack(tmp_path, "a")
    window = page.context.browser.new_context().new_page()     # (with a session of its own)
    _open(page, viewer_server, path)
    _open(window, viewer_server, path)
    page.evaluate(STROKE)
    page.locator("#saveStateButton").click()
    page.get_by_text("Saved 2 cells to a_masks_edited.tif.").wait_for()
    saved = (tmp_path / "a_masks_edited.tif").read_bytes()
    window.evaluate(STROKE)
    window.locator(NOTICE).get_by_text("holds other cells").wait_for(timeout=6000)
    with window.expect_download() as download:
        window.locator(NOTICE).get_by_role("button", name="Try again").click()
    download.value.save_as(tmp_path / "saved.tif")
    assert np.count_nonzero(tifffile.imread(tmp_path / "saved.tif")) == 6 * 36 + 3
    window.wait_for_timeout(2500)                              # (the notice does not come back by itself)
    text = window.locator(NOTICE).inner_text()
    assert "holds other cells" in text and "Downloaded 2 cells as a_masks_edited.tif." in text
    assert (tmp_path / "a_masks_edited.tif").read_bytes() == saved
    window.context.close()


def test_the_notice_names_the_stack_whose_edits_wait(page, viewer_server, tmp_path):
    """Another stack was opened before the edits were found to be in the way of others."""
    a, b = (_stack(tmp_path, name) for name in "ab")
    state = _open(page, viewer_server, a)
    tifffile.imwrite(tmp_path / "a_masks_edited.tif", np.ones(SHAPE, np.uint8))   # by another program
    with page.expect_navigation(wait_until="networkidle"):
        page.evaluate("(path) => { " + STROKE + "; ViewerFileNav.openImageByPath(path); }", str(b))
    notice = page.locator(NOTICE)
    assert notice.inner_text().startswith("The cells of a.tif are not saved to a file (a_masks_edited.tif: ")
    with page.expect_navigation(wait_until="networkidle"):
        notice.get_by_role("button", name="Open it").click()
    assert state.current_path == a and np.count_nonzero(state.current_mask_volume) == 6 * 36 + 3
    notice.get_by_role("button", name="Try again").wait_for(timeout=6000)   # and here they can be downloaded
    state.mask_unsaved = False


def test_only_the_reload_is_offered_once_the_session_is_lost(page, viewer_server, tmp_path, monkeypatch):
    _open(page, viewer_server, _stack(tmp_path, "a"))
    with _writes_fail(monkeypatch):
        page.evaluate(STROKE)
        page.locator(NOTICE).wait_for(timeout=6000)
    SESSION_MANAGER._sessions.clear()                          # what a restart of the server does
    page.locator("#saveStateButton").click()
    page.locator("[data-notice='session-lost']").wait_for()
    page.evaluate(STROKE)
    page.wait_for_timeout(2500)                                # (asks whether the stroke is on disk)
    assert page.locator(".viewer-notice").count() == 1


def test_the_stack_of_another_tab_is_not_saved_for_this_one(page, viewer_server, tmp_path):
    a, b = (_stack(tmp_path, name) for name in "ab")
    _open(page, viewer_server, a)
    _open(page.context.new_page(), viewer_server, b)
    page.evaluate(STROKE)
    page.wait_for_timeout(2500)                                # (asks whether the stroke is on disk)
    assert page.locator(NOTICE).count() == 0
    page.locator("#saveStateButton").click()
    page.locator(NOTICE).get_by_text("another image was opened").wait_for()
    assert not (tmp_path / "b_masks_edited.tif").exists()


def _pointers(pg, *events):
    """Pointer events at columns of row 20, all before the page draws the next frame."""
    pg.evaluate("""(events) => {
        const { left, top } = canvas.getBoundingClientRect();
        const places = events.map(([, x]) => imageToScreen({ x, y: 20 }));
        events.forEach(([type, , pointerType = 'mouse', pointerId = 1, button = 0], i) => {
            canvas.dispatchEvent(new PointerEvent(type, { pointerId, pointerType, bubbles: true, button,
                buttons: button ? 4 : 1, clientX: left + places[i].x, clientY: top + places[i].y }));
        }); }""", events)


def test_a_quick_stroke_keeps_its_end(page, viewer_server, tmp_path):
    """The mouse moves on and is released before the page draws the next frame."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    _pointers(page, ("pointerdown", 10), ("pointermove", 25), ("pointermove", 40), ("pointerup", 40))
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    painted = np.flatnonzero(state.current_mask_volume.any(axis=(0, 1)))
    assert painted[0] <= 10 and painted[-1] >= 39


@pytest.mark.parametrize("breaks", [
    [("pointerdown", 30, "mouse", 2, 1), ("pointerup", 30, "mouse", 2, 1)],
    [("pointerdown", 30, "touch", 2), ("pointerup", 30, "touch", 2)],
    [("pointerdown", 30, "touch", 2), ("pointerdown", 40, "touch", 3),
     ("pointerup", 30, "touch", 2), ("pointerup", 40, "touch", 3)],
], ids=["mouse pan", "touch pan", "pinch"])
def test_a_stroke_that_is_broken_off_is_kept(page, viewer_server, tmp_path, breaks):
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    _pointers(page, ("pointerdown", 10), ("pointermove", 25), *breaks, ("pointermove", 45), ("pointerup", 45))
    shown = _shown(page)
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    painted = np.flatnonzero(shown.any(axis=0))
    assert painted[0] <= 10 and 24 <= painted[-1] < 40
    assert np.array_equal(state.current_mask_volume.any(axis=0), shown > 0)
    assert np.array_equal(_shown(page) > 0, shown > 0)
    page.evaluate("() => { undo(); return window.__viewerVolumeEditsSent(); }")
    assert not state.current_mask_volume.any()


@pytest.mark.parametrize("tool", ["draw", "erase"])
def test_a_pinch_leaves_the_stack_as_it_was(page, viewer_server, tmp_path, tool):
    """The first finger begins to draw, or erases where there is nothing. That is not an edit,
    and the edit before it stays."""
    state = _open(page, viewer_server, _stack(tmp_path, "a", masks=False))
    _pointers(page, ("pointerdown", 10), ("pointermove", 25), ("pointerup", 25))
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    before, shown = state.current_mask_volume.copy(), _shown(page)
    assert before.any() and not shown[:, 35:].any()
    page.evaluate("(tool) => { document.getElementById('fingerDrawToggle').checked = true; selectToolMode(tool); }", tool)
    _pointers(page, ("pointerdown", 42, "touch", 2), ("pointermove", 48, "touch", 2), ("pointerdown", 30, "touch", 3),
              ("pointerup", 48, "touch", 2), ("pointerup", 30, "touch", 3))
    page.evaluate("() => window.__viewerVolumeEditsSent()")
    page.wait_for_timeout(300)
    assert np.array_equal(state.current_mask_volume, before)
    assert np.array_equal(_shown(page), shown)
