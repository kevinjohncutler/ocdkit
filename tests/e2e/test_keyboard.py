"""The single-key shortcuts of the viewer, in a real browser. The page fixture
fails a test on any page error."""

from __future__ import annotations

import pytest

from .test_state_save import _images, _open, _reload


@pytest.mark.parametrize("key", list("mnbgiehr[]"))
def test_a_shortcut_raises_no_error(page, tmp_path, key):
    _images(tmp_path, 100, names=("a",))
    _open(page, tmp_path / "a.png")
    page.keyboard.press(key)
    page.wait_for_timeout(300)   # an error arrives a moment later


def test_m_hides_the_masks_and_the_choice_is_kept(page, tmp_path):
    _images(tmp_path, 100, names=("a",))
    _open(page, tmp_path / "a.png")
    assert page.evaluate("() => maskVisible")
    page.keyboard.press("m")
    assert not page.evaluate("() => maskVisible")
    page.wait_for_timeout(1000)   # settings are saved a moment later
    _reload(page, "a.png")
    assert not page.evaluate("() => maskVisible")
    page.keyboard.press("m")
    assert page.evaluate("() => maskVisible")
