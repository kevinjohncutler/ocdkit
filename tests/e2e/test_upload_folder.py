"""A folder picked in the browser opens as one list of images."""

from __future__ import annotations

import numpy as np
import pytest

imageio = pytest.importorskip("imageio.v2")

IMAGES = {"first.png": 40, "pos1/cells.png": 120, "pos2/cells.png": 200}


def _shown(page):
    """(file name, gray value of the first pixel) of the image on screen."""
    page.wait_for_function("() => originalImageData && originalImageData.width === 64", timeout=10000)
    return tuple(page.evaluate(
        "() => [currentImagePath.split(/[\\\\/]/).pop(), originalImageData.data[0]]"))


def test_all_images_of_the_folder_are_kept(page, tmp_path):
    for name, value in IMAGES.items():
        path = tmp_path / "picked" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((64, 64), value, np.uint8)
        image[-1, -2:] = 0, 255          # the viewer stretches the values it finds to 0..255
        imageio.imwrite(path, image)
    with page.expect_file_chooser() as chooser:
        page.evaluate("() => { ViewerFileNav.selectImageFolder(); }")
    chooser.value.set_files(tmp_path / "picked")
    page.wait_for_function(
        "() => document.querySelectorAll('#imageNavigator option[data-full-label]').length === 3",
        timeout=15000)
    names = page.evaluate("() => Array.from(document.querySelectorAll("
                          "'#imageNavigator option[data-full-label]'), (o) => o.dataset.fullLabel)")
    assert names == ["first.png", "pos1_cells.png", "pos2_cells.png"]
    seen = {}
    for name in names:
        path = page.evaluate("(n) => document.querySelector("
                             "`#imageNavigator option[data-full-label='${n}']`).value", name)
        page.evaluate("(p) => ViewerFileNav.openImageByPath(p)", path)
        page.wait_for_function("(p) => currentImagePath === p", arg=path, timeout=10000)
        page.wait_for_timeout(300)
        shown, value = _shown(page)
        seen[shown] = value
    assert seen == {"first.png": 40, "pos1_cells.png": 120, "pos2_cells.png": 200}
