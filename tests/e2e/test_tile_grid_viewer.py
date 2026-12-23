"""The tile viewer page (/grid/{sid}) in a real browser."""
import io

import imageio.v3 as iio
import numpy as np
import pytest

from ocdkit.tileserve import embed_viewer, figure_embed_height, server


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


@pytest.mark.parametrize("height, width", [(256, 512), (512, 256), (400, 400)])
def test_images_keep_their_proportions(open_grid, height, width):
    y, x = np.indices((height, width))
    disk = np.hypot(x - width / 2 + 0.5, y - height / 2 + 0.5) < 100
    image = np.dstack([disk * np.uint8(255)] * 3 + [np.full_like(disk, 255, np.uint8)])
    page = open_grid(server.register(width, height, {"": image}))
    page.wait_for_function("_warmDone", timeout=20000)
    page.set_viewport_size({"width": 500, "height": 1200})
    page.wait_for_function("cells[0].w < 500 && canvas.width === 500")
    cell = page.evaluate("({...cells[0], top: canvas.getBoundingClientRect().top})")
    shown = iio.imread(io.BytesIO(page.screenshot()))[..., 0]
    top, left = round(cell["top"] + cell["y"]) + 8, round(cell["x"]) + 8        # inside the frame
    ys, xs = np.nonzero(shown[top:top + round(cell["h"]) - 16, left:left + round(cell["w"]) - 16] > 200)
    assert abs(np.ptp(ys) - np.ptp(xs)) <= 2
    assert np.ptp(xs) + 1 == pytest.approx(200 / width * cell["w"], abs=2)


@pytest.fixture
def notebook(browser, tile_server):
    """Show embeds below each other, as a notebook does, and wait for their figures."""
    pytest.importorskip("IPython")
    page = browser.new_page(viewport={"width": 600, "height": 900})

    def show(*embeds):
        page.set_content("<!DOCTYPE html><body>" + "".join(e.data for e in embeds))
        frames = page.locator("iframe")
        for i in range(frames.count()):
            assert frames.nth(i).get_attribute("src") != "about:blank"
            frames.nth(i).scroll_into_view_if_needed()  # a frame out of view does not draw
            frames.nth(i).element_handle().content_frame().wait_for_function("_warmDone", timeout=20000)
        return page

    yield show
    page.close()


def test_figure_can_be_shown_twice(notebook, tile_server):
    sid = server.register(64, 64, {"a": np.zeros((64, 64), np.float32)})
    height = figure_embed_height(None, {"a": None}, None, has_title=False)
    embed, again = (embed_viewer(sid, tile_server, f"{tile_server}/grid/{sid}", height) for _ in range(2))
    assert len(notebook(embed, embed, again).frames) == 4


@pytest.mark.parametrize("title", [None, "A title"])
def test_frame_fits_a_figure_embedded_with_another_height(notebook, tile_server, title):
    sid = server.register(100, 200, {"a": np.zeros((200, 100), np.float32)})
    if title:
        server.set_info_extra(sid, "title", title)
    for_square = figure_embed_height(None, {"a": None}, None, has_title=bool(title))
    right = figure_embed_height(None, {"a": None}, None, has_title=bool(title), cell_aspect=2)
    page = notebook(embed_viewer(sid, tile_server, f"{tile_server}/grid/{sid}", for_square))
    page.wait_for_timeout(200)
    box = page.locator("iframe").bounding_box()
    assert box["height"] / box["width"] == pytest.approx(right / 1000, abs=0.003)
