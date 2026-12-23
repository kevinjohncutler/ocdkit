"""A transparent image shows the page behind it, and stands on the page color in the zoom view.

A WebGPU canvas paints float images instead of the browser, so they need their own check.
Needs Google Chrome (WebGPU in headless mode).
"""

from __future__ import annotations

import imagecodecs
import numpy as np
import pytest

from ocdkit.plot import image_grid
from ocdkit.tileserve.server import attach, drop, ensure_server, register_pending


@pytest.fixture(scope="module")
def gpu_browser(playwright_instance):
    try:
        b = playwright_instance.chromium.launch(
            channel="chrome", headless=True, args=["--headless=new", "--enable-unsafe-webgpu"])
    except Exception as exc:  # Chrome not installed
        pytest.skip(f"Google Chrome unavailable: {exc}")
    yield b
    b.close()


def _image(dtype):
    """Clear on the left, with red stored underneath, and white on the right."""
    img = np.ones((64, 256, 4), np.float32)
    img[:, :128] = 1, 0, 0, 0
    if dtype == np.uint8:
        return (img * 255).astype(np.uint8)
    # Enough shades to count as light, which the canvas boosts to white.
    img[:, 128:, :3] = np.linspace(0.5, 1, 128)[:, None]
    return img


def _left_and_right(page, selector):
    """The color in the middle of each half of the element ``selector`` finds."""
    x, y, w, h = page.evaluate("""(s) => {
        const r = document.querySelector(s).getBoundingClientRect();
        return [r.left, r.top, r.width, r.height]; }""", selector)
    shot = imagecodecs.png_decode(page.screenshot()).astype(int)
    row = int(y + h / 2)
    return shot[row, int(x + w / 4), :3], shot[row, int(x + 3 * w / 4), :3]


@pytest.mark.e2e
@pytest.mark.parametrize("dtype", [np.uint8, np.float32], ids=["uint8", "float"])
def test_the_page_shows_through_a_transparent_image(gpu_browser, dtype):
    bundle = image_grid([_image(dtype)])._repr_mimebundle_()
    html = (bundle[0] if isinstance(bundle, tuple) else bundle)["text/html"]
    url, sid = ensure_server(), register_pending(1, 1, ["page"])
    attach(sid, "page", f'<body style="background:#00a000">{html}</body>'.encode(), media="text/html")
    page = gpu_browser.new_page(viewport={"width": 1200, "height": 500})
    try:
        page.goto(f"{url}/attach/{sid}/page")
        if dtype == np.float32:
            page.wait_for_function(
                "[...document.querySelectorAll('.ocd-svgfig canvas')].some("
                "c => c.style.visibility === 'visible')", timeout=20000)
        page.wait_for_timeout(500)
        inline = _left_and_right(page, "g.fig-tile image")
        page.mouse.click(600, 100)
        page.wait_for_selector(".ocd-zoom-overlay.active", timeout=10000)
        page.wait_for_timeout(1000)
        zoomed = _left_and_right(page, ".ocd-zoom-canvas")
    finally:
        page.close()
        drop(sid)
    np.testing.assert_allclose(inline, [[0, 160, 0], [255] * 3], atol=4)
    np.testing.assert_allclose(zoomed, [[255] * 3, [255] * 3], atol=4)
