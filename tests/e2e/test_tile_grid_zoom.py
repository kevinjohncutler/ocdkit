"""Zooming the tile viewer page (/grid/{sid}) in a real browser."""
import io

import imageio.v3 as iio
import numpy as np
import pytest

from ocdkit.tileserve import server


@pytest.fixture(scope="module")
def tile_server():
    yield server.ensure_server()
    server.reset_server()


@pytest.fixture
def page(browser):
    context = browser.new_context(viewport={"width": 1000, "height": 1100})
    pg = context.new_page()
    pg.on("pageerror", lambda exc: pytest.fail(f"JS pageerror: {exc}"))
    yield pg
    context.close()


def gray_blocks(height, width, block=1):
    """An 8-bit gray RGBA image with one random value per block."""
    values = np.random.default_rng(0).integers(0, 256, (height // block, width // block), np.uint8)
    values = values.repeat(block, 0).repeat(block, 1)
    return np.dstack([values] * 3 + [np.full_like(values, 255)])


def open_image(page, url, image):
    sid = server.register(image.shape[1], image.shape[0], {"a": image})
    page.goto(f"{url}/grid/{sid}")
    page.wait_for_function("_warmDone && cells.length", timeout=20000)


def screenshot(page):
    return iio.imread(io.BytesIO(page.screenshot()))[..., 0].astype(int)


def shown_and_source(page, image):
    """The gray values on the screen and in the image, at the image pixels in view."""
    top, cell, vp = page.evaluate(
        "[canvas.getBoundingClientRect().top, cells[0], vpFor()]")
    height, width = image.shape[:2]
    margin = 0.2                                        # keep off the frame and the title
    axes = []
    for n, start, size, origin, extent in ((height, vp["y"], vp["h"], top + cell["y"], cell["h"]),
                                           (width, vp["x"], vp["w"], cell["x"], cell["w"])):
        index = np.arange(np.ceil((start + margin * size) * n), np.floor((start + (1 - margin) * size) * n))
        axes.append((index.astype(int), (origin + ((index + 0.5) / n - start) / size * extent).astype(int)))
    (rows, ys), (cols, xs) = axes
    return screenshot(page)[np.ix_(ys, xs)], image[np.ix_(rows, cols)][..., 0].astype(int)


def test_image_larger_than_a_texture_is_sharp_when_zoomed(page, tile_server):
    page.add_init_script("""
        const proto = WebGL2RenderingContext.prototype, get = proto.getParameter, put = proto.texImage2D;
        proto.getParameter = function(p) { return p === this.MAX_TEXTURE_SIZE ? 1024 : get.call(this, p); };
        window.largest = 0;
        proto.texImage2D = function(...a) { largest = Math.max(largest, a[3], a[4]); return put.apply(this, a); };
    """)
    image = gray_blocks(4096, 4096)
    open_image(page, tile_server, image)
    page.evaluate("view = {cx: 0.3, cy: 0.7, s: 1 / 25}; draw()")
    page.wait_for_function("_detail.size && !_detailReq.size", timeout=10000)
    shown, source = shown_and_source(page, image)
    assert source.size > 9000
    assert np.abs(shown - source).max() <= 1
    assert page.evaluate("largest") <= 1024


def test_wide_image_is_drawn_with_webgpu(playwright_instance, tile_server):
    try:
        chrome = playwright_instance.chromium.launch(
            channel="chrome", headless=True, args=["--headless=new", "--enable-unsafe-webgpu"])
    except Exception as e:                              # noqa: BLE001 - Chrome is not installed
        pytest.skip(f"needs Google Chrome: {e}")
    try:
        page = chrome.new_page(viewport={"width": 1000, "height": 1100})
        messages = []
        page.on("console", lambda m: messages.append(m.text) if m.type in ("error", "warning") else None)
        image = gray_blocks(600, 9000)
        open_image(page, tile_server, image)
        if page.evaluate("backend.name") != "webgpu":
            pytest.skip("needs WebGPU")
        page.evaluate("view = {cx: 0.5, cy: 0.5, s: 1 / 25}; draw()")
        page.wait_for_function("texCache.has('a/4')", timeout=10000)
        page.wait_for_timeout(300)
        shown, source = shown_and_source(page, image)
        assert np.abs(shown - source).max() <= 1
        assert not [m for m in messages if "exture" in m]
    finally:
        chrome.close()


def test_figure_taller_than_the_largest_canvas_is_drawn(browser, tile_server):
    """Two images of 8 to 1 below each other are about 30000 device pixels high here."""
    context = browser.new_context(viewport={"width": 1000, "height": 1100}, device_scale_factor=2)
    try:
        page = context.new_page()
        ramp = np.linspace(0, 1, 2048, dtype=np.float32)[:, None].repeat(256, 1)
        color = np.dstack([ramp] * 3)
        sid = server.register_pending(256, 2048, ["a", "b"], grid=[["a"], ["b"]])
        for label in "ab":
            server.fill(sid, label, (color * 255).round().astype(np.uint8), {"mode": "rgb"})
        page.goto(f"{tile_server}/grid/{sid}")
        page.wait_for_function("_warmDone && cells.length", timeout=20000)
        top, cell = page.evaluate("[canvas.getBoundingClientRect().top, cells[0]]")
        ys = np.arange(200, 1000, 50)
        shown = screenshot(page)[2 * ys, int(2 * (cell["x"] + cell["w"] / 4))]
        assert np.abs(shown - 255 * (ys - top - cell["y"]) / cell["h"]).max() <= 2
    finally:
        context.close()


FULL_VIEW = {"cx": 0.5, "cy": 0.5, "s": 1}


@pytest.fixture
def cell_page(page, tile_server):
    """The page of one image, and a function that gives a point of its cell."""
    open_image(page, tile_server, gray_blocks(512, 512, 8))
    left, top, width, height = page.evaluate(
        "[cells[0].x, canvas.getBoundingClientRect().top + cells[0].y, cells[0].w, cells[0].h]")
    return page, lambda fx, fy: (left + fx * width, top + fy * height)


def zoom(page, point, delta):
    page.mouse.move(*point)
    page.mouse.wheel(0, delta)
    page.wait_for_timeout(50)


def test_zooming_out_returns_to_the_full_picture(cell_page):
    page, at = cell_page
    full = screenshot(page)
    zoom(page, at(0.9, 0.9), -1500)
    assert page.evaluate("view.s") < 0.2
    zoom(page, at(0.1, 0.1), 600)
    vp = page.evaluate("vpFor()")
    assert min(vp["x"], vp["y"], 1 - vp["x"] - vp["w"], 1 - vp["y"] - vp["h"]) >= -1e-9
    zoom(page, at(0.1, 0.1), 3000)
    assert page.evaluate("view") == FULL_VIEW
    assert (screenshot(page) == full).all()


def test_double_click_returns_to_the_full_picture(cell_page):
    page, at = cell_page
    zoom(page, at(0.3, 0.6), -1500)
    assert page.evaluate("view.s") < 0.2
    page.mouse.dblclick(*at(0.5, 0.5))
    assert page.evaluate("view") == FULL_VIEW


def test_dragging_keeps_the_image_in_its_frame(cell_page):
    page, at = cell_page

    def drag(start, end):
        page.mouse.move(*at(*start))
        page.mouse.down()
        page.mouse.move(*at(*end), steps=4)
        page.mouse.up()
        return page.evaluate("view")

    assert drag((0.1, 0.1), (0.8, 0.8)) == FULL_VIEW
    zoom(page, at(0.5, 0.5), -500)
    before = page.evaluate("view")
    moved = drag((0.5, 0.5), (0.4, 0.4))
    assert moved["cx"] == pytest.approx(before["cx"] + 0.1 * before["s"], abs=1e-3)
    corner = drag((0.05, 0.05), (0.95, 0.95))
    corner = drag((0.05, 0.05), (0.95, 0.95))
    assert corner["cx"] == corner["cy"] == pytest.approx(corner["s"] / 2)


def test_snapping_to_a_cell_at_the_edge_still_centers_it(cell_page):
    page, _ = cell_page
    page.evaluate("_cellBoxes = new Map([[1, [0, 0, 20, 20]]]); snapToCell(1)")
    assert page.evaluate("[view.cx, view.cy]") == [10 / 512, 10 / 512]
