"""Undo and redo over everything that replaces all labels of a 2D image (the color mode, a
segmentation, Clear all masks), in a real browser with real strokes."""

from __future__ import annotations

import base64

import imageio.v2 as imageio
import numpy as np
import pytest

from .test_state_save import _images, _open, _reload, _stroke, _wait_until_saved

SIZE = 600


def _cells():
    """Touching cells with sparse labels."""
    y, x = np.mgrid[:SIZE, :SIZE] // 40
    labels = ((y * 15 + x) * 3 + 5).astype(np.uint32)
    labels[(x + y) % 5 == 0] = 0
    return labels


@pytest.fixture
def labeled(page, tmp_path):
    """The page with the cells of a mask file, and nothing to undo."""
    _images(tmp_path, SIZE, names=("a",))
    imageio.imwrite(tmp_path / "a_masks.png", _cells().astype(np.uint16))
    _open(page, tmp_path / "a.png")
    page.wait_for_function("() => nColorActive && maskValues.some((v) => v)")
    return page


def _state(page):
    """What the image shows, the cell labels behind it, and whether they are colors."""
    shown, cells, colors = page.evaluate("""() => {
      const encode = (labels) => labels && ViewerState.base64FromUint8(
        new Uint8Array(labels.buffer, labels.byteOffset, labels.byteLength));
      return [encode(maskValues), encode(nColorInstanceMask), nColorActive];
    }""")
    return shown, cells, colors


def _shown(page):
    return np.frombuffer(base64.b64decode(_state(page)[0]), np.uint32).reshape(SIZE, SIZE)


def _steps(page):
    return page.evaluate("() => [ViewerHistory.getUndoCount(), ViewerHistory.getRedoCount()]")


def _switch(page):
    was_on = page.evaluate("() => nColorActive")
    page.keyboard.press("n")
    page.wait_for_function("(was) => nColorActive !== was", arg=was_on, timeout=10000)


def _segment(page):
    page.evaluate("async () => { await runSegmentation(); }")
    assert page.text_content("#segmentStatus") == "Segmentation complete."


def _paint(label, dy):
    def act(page):
        page.evaluate("(label) => applyCurrentLabel(label)", label)
        _stroke(page, dy)
    return act


def _clear(page):
    page.evaluate("() => performClearMasks()")


@pytest.mark.parametrize("start", ["colors", "labels"])
def test_every_step_is_undone_and_done_again(labeled, start):
    page = labeled
    if start == "labels":
        _switch(page)
        page.evaluate("() => ViewerHistory.clear()")
    acts = [_paint(2, -100), _switch, _paint(77, -50), _paint(3, 0), _switch, _paint(1, 50), _segment,
            _paint(2, 100), _switch, _clear, _paint(4, 0), _switch]
    states = [_state(page)]
    for act in acts:
        act(page)
        states.append(_state(page))
        assert states[-1] != states[-2]
    assert _steps(page) == [len(acts), 0]

    for state in states[-2::-1]:
        page.keyboard.press("ControlOrMeta+z")
        assert _state(page) == state
    assert _steps(page) == [0, len(acts)]
    for state in states[1:]:
        page.keyboard.press("ControlOrMeta+Shift+z")
        assert _state(page) == state

    # the same after a reload with steps on both lists
    for _ in range(6):
        page.locator("#undoButton").click()
    _wait_until_saved(page)
    _reload(page, "a.png")
    assert _state(page) == states[-7]
    for state in states[-8::-1]:
        page.locator("#undoButton").click()
        assert _state(page) == state
    for state in states[1:]:
        page.locator("#redoButton").click()
        assert _state(page) == state


def test_undo_after_a_switch_first_switches_back(labeled):
    page = labeled
    _switch(page)
    assert np.array_equal(_shown(page), _cells())
    _paint(77, 0)(page)
    painted = _shown(page)
    assert (painted == 77).any()
    _switch(page)
    assert _shown(page).max() <= 5
    page.keyboard.press("ControlOrMeta+z")
    assert np.array_equal(_shown(page), painted)
    assert page.evaluate("() => [nColorActive, currentLabel]") == [False, 77]
    assert page.locator("#labelColorMode [data-mode='ncolor']").get_attribute("aria-pressed") != "true"
    page.keyboard.press("ControlOrMeta+z")
    assert np.array_equal(_shown(page), _cells())


def test_switching_straight_back_leaves_nothing_to_undo(labeled):
    page = labeled
    _paint(2, 0)(page)   # joins cells of one color, which would get other colors
    before = _state(page)
    for _ in range(3):
        _switch(page)
        assert _steps(page) == [2, 0]
        _switch(page)
        assert _state(page) == before
        assert _steps(page) == [1, 0]
    page.keyboard.press("ControlOrMeta+z")
    assert _steps(page) == [0, 1]
    _switch(page)
    assert np.array_equal(_shown(page), _cells())


@pytest.mark.parametrize("colors", [True, False], ids=["colors", "labels"])
def test_a_segmentation_and_its_sliders_are_one_step(labeled, colors):
    page = labeled
    if not colors:
        _switch(page)
    _paint(3, 0)(page)
    by_hand, count = _state(page), _steps(page)[0]
    _segment(page)
    first = _state(page)
    assert first != by_hand
    # a slider replaces the result, without a stroke in between
    page.evaluate("""async () => {
      const labels = Uint32Array.from(maskValues, (v, i) => (i % 600 < 300 ? 7 : 0));
      await showSegmentation({ mask: ViewerState.base64FromUint8(new Uint8Array(labels.buffer)) });
    }""")
    second = _state(page)
    assert second not in (first, by_hand)
    assert _steps(page) == [count + 1, 0]
    page.keyboard.press("ControlOrMeta+z")
    assert _state(page) == by_hand
    page.keyboard.press("ControlOrMeta+Shift+z")
    assert _state(page) == second


@pytest.mark.parametrize("run", ["runSegmentation", "triggerMaskRebuild"])
def test_a_segmentation_that_comes_late_does_not_change_the_next_image(page, tmp_path, run):
    _images(tmp_path, SIZE)
    _open(page, tmp_path / "a.png")
    page.evaluate("""() => {
      canRebuildMask = true;
      const { fetch } = window;
      window.fetch = async (url, options) => {
        const response = await fetch(url, options);
        if (/segment$/.test(url)) await new Promise((answer) => { window.answer = answer; });
        return response;
      };
    }""")
    page.evaluate("(run) => { window[run](); }", run)
    page.wait_for_function("() => window.answer", timeout=10000)
    _open(page, tmp_path / "b.png")
    page.evaluate("() => window.answer()")
    page.wait_for_function("() => !isSegmenting", timeout=10000)
    assert not _shown(page).any()
    assert _steps(page) == [0, 0]
    assert page.evaluate("() => ViewerState.isStateDirty()") is False


@pytest.mark.parametrize("key", ["n", "ControlOrMeta+z"])
def test_a_key_during_a_stroke_does_not_mix_up_the_steps(labeled, key):
    page = labeled
    _switch(page)
    _paint(77, 0)(page)
    before = _state(page)
    box = page.locator("#viewer").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2 + 20
    page.mouse.move(x - 60, y)
    page.mouse.down()
    page.mouse.move(x, y, steps=4)
    page.keyboard.press(key)
    page.wait_for_timeout(500)
    page.mouse.move(x + 60, y, steps=4)
    page.mouse.up()
    assert _steps(page) == [3, 0]
    page.keyboard.press("ControlOrMeta+z")
    assert _state(page) == before


def test_a_stroke_during_the_coloring_comes_before_it(labeled):
    page = labeled
    _switch(page)
    page.evaluate("""() => {
      ViewerHistory.clear();   // or the switch would only be taken back
      window.color = ViewerNColor.color;
      ViewerNColor.color = async (...args) => {
        const found = await color(...args);
        await new Promise((answer) => { window.answer = answer; });
        return found;
      };
    }""")
    page.evaluate("() => applyCurrentLabel(77)")
    page.keyboard.press("n")
    box = page.locator("#viewer").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(x - 60, y)
    page.mouse.down()
    page.mouse.move(x, y, steps=4)
    page.wait_for_function("() => window.answer")
    page.evaluate("() => { ViewerNColor.color = color; answer(); }")
    page.wait_for_timeout(300)
    assert page.evaluate("() => nColorActive") is False
    page.mouse.move(x + 60, y, steps=4)
    page.mouse.up()
    page.wait_for_function("() => nColorActive", timeout=10000)
    page.keyboard.press("ControlOrMeta+z")
    assert 77 in _shown(page)
    page.keyboard.press("ControlOrMeta+z")
    assert np.array_equal(_shown(page), _cells())


def _overlay(page):
    """The affinity graph and the outlines, which are drawn from it."""
    return page.evaluate("""() => {
      const count = (values) => values.reduce((sum, value) => sum + (value ? 1 : 0), 0);
      const graph = affinityGraphInfo && affinityGraphInfo.values;
      return [graph ? count(graph) : null, count(outlineState)];
    }""")


def test_undo_brings_back_the_display_as_it_was(labeled):
    """The labels of a file have no affinity graph, those of a segmentation have one."""
    page = labeled
    assert _overlay(page) == [None, 0]
    _clear(page)
    page.keyboard.press("ControlOrMeta+z")
    assert _overlay(page) == [None, 0]

    page.evaluate("() => { affinitySegEnabled = false; }")   # so that the page builds the graph
    _segment(page)
    _segment(page)   # in the same step, as with a slider
    segmented = _overlay(page)
    assert segmented[0] and segmented[1]
    _clear(page)
    page.keyboard.press("ControlOrMeta+z")
    assert _overlay(page) == segmented
    page.keyboard.press("ControlOrMeta+z")
    assert _overlay(page) == [None, 0]
    page.keyboard.press("ControlOrMeta+Shift+z")
    assert _overlay(page) == segmented
    page.keyboard.press("ControlOrMeta+Shift+z")
    assert _overlay(page) == [None, 0]


def test_the_steps_need_little_memory(labeled):
    page = labeled
    _switch(page)
    _paint(9, 0)(page)
    _switch(page)
    _clear(page)
    sizes = page.evaluate("""() => {
      const size = (value) => (ArrayBuffer.isView(value) ? value.byteLength
        : value && typeof value === 'object' ? Object.values(value).reduce((sum, part) => sum + size(part), 0) : 0);
      return ViewerHistory.getUndoStack().map(size);
    }""")
    assert max(sizes) < SIZE * SIZE   # of 16 bytes per pixel in two label images before and after
