"""The arrow keys in the zoom view follow the grid, past any empty cells."""

from __future__ import annotations

import numpy as np
import pytest

from ocdkit.plot import image_grid


@pytest.mark.e2e
def test_arrow_keys_stay_in_the_column(browser):
    a, b, c, d, e = (np.full((64, 64), v, np.uint8) for v in (40, 80, 120, 160, 200))
    fig = image_grid([[a, None, b], [c, d], [None, None, e]],
                     plot_labels=[["a", None, "b"], ["c", "d"], [None, None, "e"]])
    bundle = fig._repr_mimebundle_()
    html = (bundle[0] if isinstance(bundle, tuple) else bundle)["text/html"]
    page = browser.new_page(viewport={"width": 1000, "height": 1000})
    try:
        page.set_content(html)
        page.locator("g.fig-tile").first.click()
        page.wait_for_selector(".ocd-zoom-overlay.active")      # it takes keys from the next frame on
        title = page.locator(".ocd-zoom-title")
        shown = [title.text_content()]
        for key in ("Down", "Right", "Up", "Right", "Up", "Left"):
            page.keyboard.press(f"Arrow{key}")
            shown.append(title.text_content())
        # Nothing is above d. Above e is an empty cell, and then b.
        assert shown == ["a", "c", "d", "d", "e", "b", "a"]
    finally:
        page.close()
