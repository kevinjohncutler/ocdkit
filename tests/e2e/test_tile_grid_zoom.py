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
    margin = 0.05                                       # keep off the frame and the title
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
    assert source.size > 10000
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
