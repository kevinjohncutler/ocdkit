"""Hand edits on a 2D image are kept, in a real browser with real strokes: over a
switch to another image, a reload, and a restart of the server, when the page is
hidden or closed, when a save is refused, and when two windows show the same image."""

from __future__ import annotations

import time

import imageio.v2 as imageio
import numpy as np
import pytest

from ocdkit.viewer.exceptions import APIError
from ocdkit.viewer.session import SESSION_MANAGER
from ocdkit.viewer.state_store import STATE_STORE, state_dir

NOTICE = "[data-notice='unsaved-edits']"


def _images(folder, size, names=("a", "b")):
    rng = np.random.default_rng(0)
    for name in names:
        imageio.imwrite(folder / f"{name}.png", rng.integers(0, 256, (size, size), np.uint8))


def _open(page, path):
    page.evaluate("(path) => ViewerFileNav.openImageByPath(path)", str(path))
    _wait_for_image(page, path.name)


def _wait_for_image(page, name):
    page.wait_for_function(
        "(name) => currentImageName === name && ViewerState.isReady()", arg=name, timeout=20000)
    page.wait_for_timeout(300)  # the view fits itself to the image


def _stroke(page, dy=0):
    """A real drag across the middle of the view, dy screen pixels below it."""
    box = page.locator("#viewer").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 + dy
    page.mouse.move(x - 60, y)
    page.mouse.down()
    page.mouse.move(x + 60, y, steps=8)
    page.mouse.up()


def _painted(page):
    return page.evaluate("() => maskValues.reduce((n, v) => n + (v ? 1 : 0), 0)")


def _wait_until_saved(page):
    page.wait_for_function("() => !ViewerState.isStateDirty()", timeout=20000)


def _reload(page, name):
    page.reload()
    _wait_for_image(page, name)


def _file(path):
    """The saved edits of an image."""
    return state_dir() / "edits" / STATE_STORE.key(str(path.resolve()))


def _checksum(page):
    """Of the labels on the page, the cell labels behind their colors, and the outlines."""
    return page.evaluate("""async () => {
      const sums = [];
      for (const labels of [maskValues, nColorInstanceMask || new Uint32Array(0), outlineState]) {
        const digest = await crypto.subtle.digest('SHA-256', labels);
        sums.push(new Uint8Array(digest).join());
      }
      return sums;
    }""")


def test_a_stroke_made_just_before_the_next_image_is_kept(page, tmp_path):
    _images(tmp_path, 600)
    _open(page, tmp_path / "a.png")
    _stroke(page)
    _wait_until_saved(page)
    _stroke(page, 120)
    painted = _painted(page)
    page.evaluate("() => navigateDirectory(1)")
    _wait_for_image(page, "b.png")
    assert _painted(page) == 0
    page.evaluate("() => navigateDirectory(-1)")
    _wait_for_image(page, "a.png")
    assert _painted(page) == painted > 0


def _without_timer(page):
    """From here on, no save comes by itself some time after a change."""
    page.evaluate("""() => {
      const { setTimeout } = window;
      window.setTimeout = (act, ms, ...rest) => (ms === 600 ? 0 : setTimeout(act, ms, ...rest));
    }""")


def _hide(page):
    """What a page sees when the user goes to another tab."""
    page.evaluate("""() => {
      Object.defineProperty(document, 'visibilityState', { value: 'hidden' });
      document.dispatchEvent(new Event('visibilitychange'));
    }""")


@pytest.mark.parametrize("act", [lambda page: page.locator("#saveStateButton").click(), _hide],
                         ids=["save button", "hidden tab"])
def test_a_save_does_not_wait_for_its_timer(page, tmp_path, act):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    _without_timer(page)
    _stroke(page)
    page.mouse.wheel(0, -240)
    page.wait_for_timeout(1000)
    assert page.evaluate("() => ViewerState.isStateDirty()") is True
    act(page)
    _wait_until_saved(page)
    checksum, scale = _checksum(page), page.evaluate("() => viewState.scale")
    page.evaluate("() => { window.onbeforeunload = (event) => event.stopImmediatePropagation(); }")
    _reload(page, "a.png")
    assert _checksum(page) == checksum
    assert page.evaluate("() => viewState.scale") == scale


def test_closing_the_page_asks_while_edits_are_unsaved(page, tmp_path):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    _without_timer(page)
    _stroke(page)
    edits, asked = _file(tmp_path / "a.png"), []

    def stay(dialog):
        deadline = time.monotonic() + 10
        while not edits.exists() and time.monotonic() < deadline:
            time.sleep(0.05)   # the save goes on while the page waits for the answer
        asked.append((dialog.type, edits.exists()))
        dialog.dismiss()

    page.on("dialog", stay)
    page.close(run_before_unload=True)
    _wait_until_saved(page)
    assert asked == [("beforeunload", True)]

    # the page works on
    def picture():
        page.mouse.move(5, 5)
        page.wait_for_timeout(300)
        return page.locator("#viewer").screenshot()

    before = picture()
    _stroke(page, 120)
    after = picture()
    assert after != before
    page.evaluate("() => ViewerState.saveViewerState()")

    # also when the user has left it and comes back with the Back button
    page.evaluate("() => { for (const type of ['pagehide', 'pageshow']) window.dispatchEvent(new Event(type)); }")
    page.evaluate("() => undo()")
    assert picture() != after
    page.evaluate("() => ViewerState.saveViewerState()")

    # nothing is unsaved now
    with page.expect_event("close"):
        page.close(run_before_unload=True)
    assert len(asked) == 1


@pytest.fixture
def refusing(monkeypatch):
    """A server that takes no save until ``refusing.clear()``."""
    reasons = ["the disk is full"]
    save = STATE_STORE.save

    async def save_or_refuse(*args):
        if reasons:
            raise APIError(reasons[0])
        return await save(*args)

    monkeypatch.setattr(STATE_STORE, "save", save_or_refuse)
    return reasons


def test_a_refused_save_keeps_the_page_on_the_image(page, tmp_path, refusing):
    _images(tmp_path, 600)
    _open(page, tmp_path / "a.png")
    _stroke(page)
    painted = _painted(page)
    page.evaluate("() => navigateDirectory(1)")
    notice = page.locator(NOTICE)
    notice.wait_for(timeout=10000)
    assert "Your edits to a.png are not saved (the disk is full)." in notice.inner_text()
    assert page.evaluate("() => currentImageName") == "a.png"
    assert _painted(page) == painted

    refusing.clear()
    notice.get_by_role("button", name="Try again").click()
    notice.wait_for(state="detached", timeout=10000)
    page.evaluate("() => navigateDirectory(1)")
    _wait_for_image(page, "b.png")
    page.evaluate("() => navigateDirectory(-1)")
    _wait_for_image(page, "a.png")
    assert _painted(page) == painted


def test_the_user_can_leave_unsaved_edits_behind(page, tmp_path, refusing):
    _images(tmp_path, 600)
    _open(page, tmp_path / "a.png")
    _stroke(page)
    page.select_option("#imageNavigator", str(tmp_path / "b.png"))
    notice = page.locator(NOTICE)
    notice.wait_for(timeout=10000)
    assert page.input_value("#imageNavigator") == str(tmp_path / "a.png")
    notice.get_by_role("button", name="Leave anyway").click()
    _wait_for_image(page, "b.png")
    assert notice.count() == 0


def test_five_strokes_on_a_large_image_survive_a_reload(page, tmp_path):
    _images(tmp_path, 2048, names=("a",))
    _open(page, tmp_path / "a.png")
    for n in range(5):
        _stroke(page, 50 * n - 100)
    painted, checksum = _painted(page), _checksum(page)
    _wait_until_saved(page)
    assert _file(tmp_path / "a.png").stat().st_size < 1_000_000   # 33 MB of labels
    _reload(page, "a.png")
    assert _painted(page) == painted > 0
    assert _checksum(page) == checksum


def test_clear_all_masks_can_be_undone_after_a_reload(page, tmp_path):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    painted = [0]
    for dy in (-100, 0, 100):
        _stroke(page, dy)
        painted.append(_painted(page))
    checksum = _checksum(page)
    page.locator("#clearMasksButton").click()
    page.locator(".omni-confirm-primary").click()
    page.wait_for_function("() => maskValues.every((v) => !v)")
    _wait_until_saved(page)
    _reload(page, "a.png")
    assert _painted(page) == 0

    page.locator("#undoButton").click()
    assert _painted(page) == painted[3]
    labels, _, outlines = _checksum(page)
    assert [labels, outlines] == checksum[::2]
    for count in painted[2::-1]:
        page.locator("#undoButton").click()
        assert _painted(page) == count
    for count in [*painted[1:], 0]:
        page.locator("#redoButton").click()
        assert _painted(page) == count


def test_a_zoom_step_is_kept_without_saving_the_labels_again(page, tmp_path):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    _stroke(page)
    _wait_until_saved(page)
    saved_at = _file(tmp_path / "a.png").stat().st_mtime_ns
    asked = []
    page.on("dialog", lambda dialog: (asked.append(dialog.type), dialog.accept()))
    page.mouse.wheel(0, -240)
    scale = page.evaluate("() => viewState.scale")
    _reload(page, "a.png")   # at once
    assert page.evaluate("() => viewState.scale") == scale
    assert _file(tmp_path / "a.png").stat().st_mtime_ns == saved_at
    assert asked == []


def test_the_graph_of_a_model_is_kept_while_it_belongs_to_the_labels(page, tmp_path):
    _images(tmp_path, 64, names=("a",))
    _open(page, tmp_path / "a.png")
    page.evaluate("""() => {
      setSegMode('affinity', { silent: true });
      const labels = new Uint32Array(64 * 64).fill(1);
      const steps = affinitySteps.map((step) => step.slice());
      const cut = new Uint8Array(steps.length * labels.length);   // no two pixels belong together
      cut[0] = 1;
      const encode = (array) => ViewerState.base64FromUint8(new Uint8Array(array.buffer));
      nColorActive = false;
      applySegmentationMask({ mask: encode(labels), affinityGraph: { width: 64, height: 64, steps, encoded: encode(cut) } });
    }""")
    links = "() => (affinityGraphInfo ? affinityGraphInfo.values.reduce((a, b) => a + b, 0) : 0)"
    assert page.evaluate(links) == 1
    page.evaluate("() => { maskValues[0] = maskValues[1] = 2; updateAffinityGraphForIndices([0, 1]); }")
    edited = page.evaluate(links)
    assert 1 < edited < 100
    _wait_until_saved(page)
    checksum = _checksum(page)
    _reload(page, "a.png")
    assert page.evaluate(links) == edited
    assert _checksum(page) == checksum

    page.evaluate("() => undo()")
    assert _painted(page) == page.evaluate(links) == 0
    _wait_until_saved(page)
    _reload(page, "a.png")
    assert page.evaluate(links) == 0


def test_a_stroke_survives_a_restart_of_the_server(page, tmp_path):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    _stroke(page)
    _wait_until_saved(page)
    checksum = _checksum(page)
    SESSION_MANAGER._sessions.clear()   # all that the server has in memory
    _stroke(page, 120)                  # the open page can still save
    _wait_until_saved(page)
    assert _checksum(page) != checksum
    checksum = _checksum(page)
    _reload(page, "a.png")
    assert _checksum(page) == checksum


def test_two_windows_on_one_image(page, tmp_path):
    _images(tmp_path, 600, names=("a",))
    _open(page, tmp_path / "a.png")
    other = page.context.new_page()
    other.goto(page.url)
    _wait_for_image(other, "a.png")
    _stroke(page)
    _wait_until_saved(page)

    _stroke(other, 120)
    notice = other.locator(NOTICE)
    notice.wait_for(timeout=10000)
    assert "Your edits to a.png are not saved (another window has saved other edits)." in notice.inner_text()
    mine = _checksum(other)
    notice.get_by_role("button", name="Keep mine").click()
    notice.wait_for(state="detached", timeout=10000)

    _stroke(page, -120)
    notice = page.locator(NOTICE)
    notice.wait_for(timeout=10000)
    notice.get_by_role("button", name="Reload").click()
    notice.wait_for(state="detached", timeout=10000)
    _wait_for_image(page, "a.png")
    assert _checksum(page) == mine
    _stroke(page, -120)
    _wait_until_saved(page)


def test_edits_that_could_not_be_loaded_are_not_replaced_unasked(page, tmp_path, monkeypatch):
    _images(tmp_path, 600)
    _open(page, tmp_path / "a.png")
    _stroke(page)
    _wait_until_saved(page)
    checksum, saved = _checksum(page), _file(tmp_path / "a.png").read_bytes()
    _open(page, tmp_path / "b.png")

    def unreadable(key):
        raise APIError("the disk does not answer")

    with monkeypatch.context() as patch:
        patch.setattr(STATE_STORE, "load", unreadable)
        _open(page, tmp_path / "a.png")
    assert "could not be loaded" in page.locator("[data-notice='unreadable-edits']").inner_text()
    assert _painted(page) == 0
    _stroke(page, 120)
    notice = page.locator(NOTICE)
    notice.wait_for(timeout=10000)
    assert _file(tmp_path / "a.png").read_bytes() == saved
    notice.get_by_role("button", name="Reload").click()
    notice.wait_for(state="detached", timeout=10000)
    _wait_for_image(page, "a.png")
    assert _checksum(page) == checksum


def test_labels_that_an_earlier_version_kept_in_the_browser_load_once(page, tmp_path):
    _images(tmp_path, 64, names=("a", "b"))
    path = str(tmp_path / "a.png")
    page.evaluate("""(path) => {
      const labels = Uint32Array.from({ length: 64 * 64 }, (_, i) => (i < 640 ? 3 : 0));
      const mask = ViewerState.base64FromUint8(new Uint8Array(labels.buffer));
      localStorage.setItem('VIEWER_STATE:' + path, JSON.stringify({
        width: 64, height: 64, mask, maskHasNonZero: true, undoStack: [], redoStack: [],
        nColorActive: false, brushDiameter: 9, timestamp: 1,
      }));
    }""", path)
    _open(page, tmp_path / "a.png")
    assert _painted(page) == 640
    assert page.evaluate("() => brushDiameter") == 9
    _wait_until_saved(page)
    local = page.evaluate("(path) => JSON.parse(localStorage.getItem('VIEWER_STATE:' + path))", path)
    assert "mask" not in local and local["brushDiameter"] == 9
    page.evaluate("() => localStorage.clear()")
    _reload(page, "a.png")
    assert _painted(page) == 640
    assert page.evaluate("() => brushDiameter") == 9


def test_an_image_without_edits_in_an_earlier_version_shows_a_new_mask_file(page, tmp_path):
    _images(tmp_path, 64, names=("a",))
    page.evaluate("""(path) => {
      const mask = ViewerState.base64FromUint8(new Uint8Array(4 * 64 * 64));
      localStorage.setItem('VIEWER_STATE:' + path, JSON.stringify({
        width: 64, height: 64, mask, maskHasNonZero: false, undoStack: [], redoStack: [], brushDiameter: 9, timestamp: 1,
      }));
    }""", str(tmp_path / "a.png"))
    mask = np.zeros((64, 64), np.uint8)
    mask[:10] = 3
    imageio.imwrite(tmp_path / "a_masks.png", mask)
    _open(page, tmp_path / "a.png")
    assert _painted(page) == 640
    assert page.evaluate("() => brushDiameter") == 9
    assert page.evaluate("() => ViewerState.isStateDirty()") is False


def test_the_labels_of_a_mask_file_give_way_to_edits_only(page, tmp_path):
    _images(tmp_path, 64, names=("a", "b"))
    mask = np.zeros((64, 64), np.uint8)
    mask[:10] = 3
    imageio.imwrite(tmp_path / "a_masks.png", mask)
    _open(page, tmp_path / "a.png")
    page.wait_for_function("() => maskValues.some((v) => v)", timeout=10000)
    assert _painted(page) == 640
    assert page.evaluate("() => ViewerState.isStateDirty()") is False

    mask[:20] = 3    # another program writes the file again
    imageio.imwrite(tmp_path / "a_masks.png", mask)
    _reload(page, "a.png")
    assert _painted(page) == 1280
    page.evaluate("() => performClearMasks()")
    _wait_until_saved(page)
    _reload(page, "a.png")
    assert _painted(page) == 0


def test_clear_cache_deletes_the_edits_of_this_image_only(page, tmp_path):
    _images(tmp_path, 600)
    for name in ("b.png", "a.png"):
        _open(page, tmp_path / name)
        _stroke(page)
        _wait_until_saved(page)
    page.locator("#leftPanel").click(button="right", position={"x": 6, "y": 6})
    page.get_by_text("Clear Cache & Reload").click()
    assert "Delete the saved edits and settings of a.png?" in page.locator(".omni-confirm").inner_text()
    with page.expect_navigation():
        page.get_by_role("button", name="Delete").click()
    _wait_for_image(page, "a.png")
    assert _painted(page) == 0
    _open(page, tmp_path / "b.png")
    assert _painted(page) > 0
