"""The tile viewer page (/grid/{sid}) in a real browser."""
import numpy as np
import pytest

from ocdkit.tileserve import server


@pytest.fixture(scope="module")
def tile_server():
    yield server.ensure_server()
    server.reset_server()


@pytest.fixture
def open_grid(browser, tile_server):
    """Open the viewer page of a source in a page that fails on script errors."""
    context = browser.new_context(viewport={"width": 1000, "height": 800})

    def go(sid):
        pg = context.new_page()
        pg.on("pageerror", lambda exc: pytest.fail(f"JS pageerror: {exc}"))
        pg.goto(f"{tile_server}/grid/{sid}")
        return pg

    yield go
    context.close()


@pytest.mark.parametrize("size", [256, 1024, 2048])
def test_figure_gets_sharp_without_interaction(open_grid, size):
    y, x = np.indices((size, size)) // 2
    checkerboard = ((x + y) % 2).astype(np.float32)
    sid = server.register_pending(size, size, ["a"])
    server.fill(sid, "a", checkerboard, {"mode": "intensity", "lo": 0.0, "hi": 1.0})
    page = open_grid(sid)
    page.wait_for_function("_warmDone", timeout=20000)      # every level is on the graphics card
    # A picture of the whole page: one of only the canvas makes the page draw again.
    shown = page.screenshot()
    page.evaluate("render()")
    assert page.screenshot() == shown


def test_layers_with_any_name_are_drawn(open_grid):
    labels = ["DAPI", "R1 488", "µm", "R1#2", "a?b", "CD3/CD4", "50%"]
    sid = server.register_pending(64, 64, labels)
    for label in labels:
        server.fill(sid, label, np.zeros((64, 64), np.float32), {"mode": "intensity", "lo": 0.0, "hi": 1.0})
    page = open_grid(sid)
    page.wait_for_function("_warmDone", timeout=10000)      # stays false while a tile is missing
    assert sorted(page.evaluate("[...texCache.keys()].filter(k=>k.endsWith('/0'))")) == sorted(
        f"{label}/0" for label in labels)
