"""The tile server page outlines every piece and every hole of the hovered cell."""

from __future__ import annotations

import numpy as np
import pytest

from ocdkit.plot.contour import pack_label_contours
from ocdkit.tileserve.server import attach, drop, ensure_server, register


def _box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


@pytest.mark.e2e
def test_highlight_draws_all_loops_of_a_cell(browser):
    loops = [_box(.1, .1, .3, .3), _box(.5, .1, .9, .9), _box(.6, .4, .8, .6)[::-1]]
    url = ensure_server()
    sid = register(80, 60, {"RGB": np.zeros((60, 80, 3), np.float32)}, n_levels=1)
    attach(sid, "cellboxes", np.array([[1, 8, 6, 72, 54], [2, 0, 0, 4, 4]], "<i4").tobytes())
    attach(sid, "cellcontours",
           pack_label_contours([(1, v) for v in loops] + [(2, _box(0, 0, .05, .05))]))
    page = browser.new_page()
    try:
        page.goto(f"{url}/grid/{sid}")
        page.wait_for_function("_cellContours && _cellContours.size === 2", timeout=15000)
        page.evaluate("highlightCellInGrid(1)")
        shapes = page.evaluate("_hlPolys.map(p => p.poly.getAttribute('d'))")
    finally:
        page.close()
        drop(sid)
    assert len(shapes) == 1
    assert shapes[0].count("M") == shapes[0].count("Z") == 3
    assert shapes[0].count("L") == 9
