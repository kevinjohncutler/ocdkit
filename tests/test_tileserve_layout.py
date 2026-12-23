"""Geometry of the tile grid (tileserve.layout) and the height of its embed."""
import pytest

from ocdkit.tileserve import server
from ocdkit.tileserve.embed import figure_embed_height
from ocdkit.tileserve.layout import MAX_CELL_ASPECT, WREF, compute_layout

GRID = [["a", "b"], ["c", {"empty": "d"}]]
PANEL = {"kind": "xy"}


def test_square_images_keep_their_numbers():
    g = compute_layout(GRID, {}, PANEL, 400)
    cell = 175.2558139534884
    assert [(c["x"], c["y"], c["w"], c["h"]) for c in g["cells"]] == [
        (28.76279069767442, 8.76279069767442, cell, cell),
        (212.78139534883724, 8.76279069767442, cell, cell),
        (28.76279069767442, 192.78139534883726, cell, cell),
        (212.78139534883724, 192.78139534883726, cell, cell)]
    assert (g["canvas_h"], g["grid_h"], g["panel_h"], g["full_h"]) == (
        376.8, 359.2744186046512, 359.2744186046512, 754.4744186046512)
    assert compute_layout(GRID, {}, PANEL, 400, cell_aspect=300 / 300) == g


@pytest.mark.parametrize("height, width", [(256, 512), (300, 100)])
@pytest.mark.parametrize("panel", [None, PANEL])
def test_cells_have_the_proportions_of_the_image(height, width, panel):
    square = compute_layout(GRID, {}, panel, WREF)
    g = compute_layout(GRID, {}, panel, WREF, cell_aspect=height / width)
    a, b, c, d = g["cells"]
    for cell in g["cells"]:
        assert cell["h"] / cell["w"] == pytest.approx(height / width)
    assert [cell["x"] for cell in g["cells"]] == [cell["x"] for cell in square["cells"]]
    assert c["y"] - (a["y"] + a["h"]) == pytest.approx(g["gap"])
    assert g["canvas_h"] == pytest.approx(d["y"] + d["h"] + g["gap"])
    assert g["grid_h"] == pytest.approx(d["y"] + d["h"] - a["y"])
    assert g["panel_h"] == square["panel_h"]             # the plot has its own proportions
    assert g["full_h"] - g["canvas_h"] == pytest.approx(square["full_h"] - square["canvas_h"])
    assert figure_embed_height(GRID, {}, panel, has_title=False, cell_aspect=height / width) == (
        g["full_h"] + g["ctl_h"] + g["hud_h"])


def test_extreme_proportions_stay_visible():
    for aspect, shown in ((1 / 5000, 1 / MAX_CELL_ASPECT), (5000, MAX_CELL_ASPECT)):
        cell, = compute_layout([["a"]], {}, None, 1000, cell_aspect=aspect)["cells"]
        assert cell["h"] / cell["w"] == pytest.approx(shown)


def test_layout_route_uses_the_size_of_the_source():
    TestClient = pytest.importorskip("fastapi.testclient").TestClient
    sid = server.register_pending(200, 600, ["a", "b"])
    try:
        served = TestClient(server.make_app()).get(f"/layout/{sid}?w=500").json()
    finally:
        server.drop(sid)
    assert served == compute_layout(None, {"a": None, "b": None}, None, 500, cell_aspect=3)
