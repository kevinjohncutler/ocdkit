"""One fill of a 2D image is one undo step, whatever label it paints, in a real browser."""

from __future__ import annotations

import imageio.v2 as imageio
import numpy as np
import pytest

from .test_state_save import _images, _open

SIZE = 300
CELL, BACKGROUND = (150, 150), (20, 20)


def _labels(page):
    return np.array(page.evaluate("() => Array.from(maskValues)"), np.uint32).reshape(SIZE, SIZE)


@pytest.mark.parametrize("point, label", [(CELL, 0), (CELL, 9), (BACKGROUND, 9)])
def test_a_fill_is_one_undo_step(page, tmp_path, point, label):
    _images(tmp_path, SIZE, names=("a",))
    cells = np.zeros((SIZE, SIZE), np.uint8)
    cells[130:170, 130:170] = 5
    cells[60:90, 200:240] = 7
    imageio.imwrite(tmp_path / "a_masks.png", cells)
    _open(page, tmp_path / "a.png")
    page.wait_for_function("() => maskValues.some((v) => v)")
    page.keyboard.press("n")
    page.wait_for_function("() => !nColorActive")
    page.evaluate("() => ViewerHistory.clear()")

    x, y = page.evaluate("""([label, [x, y]]) => {
      applyCurrentLabel(label);
      const box = canvas.getBoundingClientRect();
      const at = imageToScreen({ x, y });
      return [box.left + at.x, box.top + at.y];
    }""", [label, point])
    page.keyboard.press("g")
    page.mouse.click(x, y)

    expected = cells.copy()
    expected[cells == cells[point[1], point[0]]] = label
    np.testing.assert_array_equal(_labels(page), expected)
    assert page.evaluate("() => ViewerHistory.getUndoCount()") == 1
    page.evaluate("() => undo()")
    np.testing.assert_array_equal(_labels(page), cells)
    page.evaluate("() => redo()")
    np.testing.assert_array_equal(_labels(page), expected)
