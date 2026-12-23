"""Hand edits on a 2D image are kept, in a real browser with real strokes:
over a switch to another image, and when the server refuses a save."""

from __future__ import annotations

import imageio.v2 as imageio
import numpy as np
import pytest

from ocdkit.viewer.exceptions import APIError
from ocdkit.viewer.session import SESSION_MANAGER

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
        "(name) => currentImageName === name && !ViewerState.isRestoringState()", arg=name, timeout=20000)
    page.wait_for_timeout(700)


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


@pytest.fixture
def refusing(monkeypatch):
    """A server that takes no save until ``refusing.clear()``."""
    reasons = ["the disk is full"]
    save = SESSION_MANAGER.save_viewer_state

    def save_or_refuse(*args):
        if reasons:
            raise APIError(reasons[0])
        return save(*args)

    monkeypatch.setattr(SESSION_MANAGER, "save_viewer_state", save_or_refuse)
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
