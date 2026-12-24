"""Float figures, their zoom view, and the tile page where the browser has no WebGPU device,
has one that cannot draw on a page, or takes it away while the page is open."""
import time

import imagecodecs
import numpy as np
import pytest

from ocdkit.plot import image_grid
from ocdkit.tileserve import server

NO_DEVICE = "if (window.GPU) GPU.prototype.requestAdapter = async () => null;"
# (what Chrome on Linux does when its pages are drawn in software and WebGPU was turned on)
CANNOT_DRAW = """if (window.GPUCanvasContext) {
    const { configure, getCurrentTexture } = GPUCanvasContext.prototype;
    GPUCanvasContext.prototype.configure = function (c) { this.device = c.device; configure.call(this, c); };
    GPUCanvasContext.prototype.getCurrentTexture = function () {
        const texture = getCurrentTexture.call(this); this.device.destroy(); return texture; };
}"""
TELL_LOSS = """if (window.GPUAdapter) {
    const { requestDevice } = GPUAdapter.prototype;
    GPUAdapter.prototype.requestDevice = async function (d) {
        const device = await requestDevice.call(this, d);
        device.lost.then(() => { window.deviceLost = true; });
        return device; };
}"""
DRAWN = "[...document.querySelectorAll('.ocd-svgfig canvas')].some((c) => c.style.visibility === 'visible')"
FRACTIONS = np.array([0.2, 0.5, 0.9])
# where the image is on each page
INLINE, ZOOM = ("(({ x, y, width, height }) => [x, y, width, height])("
                f"document.querySelector('{s}').getBoundingClientRect())" for s in ("g.fig-tile image", ".ocd-zoom-canvas"))
TILE = "[cells[0].x, canvas.getBoundingClientRect().top + cells[0].y, cells[0].w, cells[0].h]"


@pytest.fixture(scope="module", autouse=True)
def tile_server():
    yield server.ensure_server()
    server.reset_server()


@pytest.fixture
def addresses(tile_server):
    """The page of a figure of one float image, the page of the same image as tiles of 8 bits,
    and the colors that each shows at ``FRACTIONS`` of its width."""
    ramp = np.linspace(0, 1, 256, dtype=np.float32)
    image = np.dstack([np.tile(ramp, (64, 1))] * 3)
    bundle = image_grid([image])._repr_mimebundle_()
    html = (bundle[0] if isinstance(bundle, tuple) else bundle)["text/html"]
    sid = server.register_pending(1, 1, ["page"])
    server.attach(sid, "page", f'<body style="background:#00a000">{html}</body>'.encode(), media="text/html")
    tiles = (np.dstack([image, np.ones(image.shape[:2])]) * 255).round().astype(np.uint8)
    linear = image[0, (FRACTIONS * 256).astype(int)]
    srgb = 1.055 * linear ** (1 / 2.4) - 0.055
    return (f"{tile_server}/attach/{sid}/page", 255 * srgb,
            f"{tile_server}/grid/{server.register(256, 64, {'a': tiles})}", 255 * linear)


def colors_at(page, place):
    x, y, w, h = page.evaluate(place)
    shot = imagecodecs.png_decode(page.screenshot())
    return shot[int(y + h / 2), (x + w * FRACTIONS).astype(int), :3].astype(int)


def assert_shows(page, place, colors):
    """The image at ``place`` comes to show ``colors`` in its middle row."""
    deadline = time.time() + 10
    while True:
        shown = colors_at(page, place)
        if time.time() > deadline or np.abs(shown - colors).max() <= 6:
            break
        page.wait_for_timeout(200)
    np.testing.assert_allclose(shown, colors, atol=6)


def open_zoom(page):
    page.locator(".fig-tile").first.click()
    page.wait_for_selector(".ocd-zoom-overlay.active")


@pytest.mark.parametrize("script", [NO_DEVICE, CANNOT_DRAW], ids=["no device", "cannot draw"])
def test_images_are_shown_without_webgpu(gpu_browser, addresses, script):
    figure, figure_colors, tiles, tile_colors = addresses
    context = gpu_browser.new_context(viewport={"width": 1200, "height": 500})
    context.add_init_script(script)
    try:
        page = context.new_page()
        page.goto(figure)
        page.wait_for_timeout(1000)                     # (time to find out that nothing can be drawn)
        assert_shows(page, INLINE, figure_colors)
        open_zoom(page)
        assert_shows(page, ZOOM, figure_colors)
        page.goto(tiles)
        page.wait_for_function("_warmDone && cells.length", timeout=20000)
        assert page.evaluate("backend.name") == "webgl2"
        assert_shows(page, TILE, tile_colors)
    finally:
        context.close()


def test_images_come_back_after_the_graphics_process_ended(own_gpu_browser, addresses):
    figure, figure_colors, tiles, tile_colors = addresses
    context = own_gpu_browser.new_context(viewport={"width": 1200, "height": 500})
    context.add_init_script(TELL_LOSS)
    inline, zoom, grid = (context.new_page() for _ in range(3))
    inline.goto(figure)
    zoom.goto(figure)
    grid.goto(tiles)
    for page in (inline, zoom):
        page.bring_to_front()
        page.wait_for_function(DRAWN, timeout=20000)
    open_zoom(zoom)
    grid.bring_to_front()
    grid.wait_for_function("_warmDone && cells.length", timeout=20000)
    assert grid.evaluate("backend.name") == "webgpu"
    assert_shows(grid, TILE, tile_colors)

    own_gpu_browser.new_browser_cdp_session().send("Browser.crashGpuProcess")
    for page, place, colors in ((inline, INLINE, figure_colors), (zoom, ZOOM, figure_colors),
                                (grid, TILE, tile_colors)):
        page.bring_to_front()
        page.wait_for_function("window.deviceLost")
        assert_shows(page, place, colors)


def test_a_figure_shown_again_after_the_graphics_process_ended_can_be_zoomed(own_gpu_browser, addresses):
    # A notebook makes the output of a cell again when it is scrolled back into view. Its zoom
    # view then found textures of the lost device, and the page stopped. The full-size image
    # comes in only after the loss here, and must not leave such textures either.
    page = own_gpu_browser.new_page(viewport={"width": 1200, "height": 500})
    page.add_init_script(TELL_LOSS)
    held = []
    page.route("**/hires*", lambda route: held.append(route))
    page.goto(addresses[0])
    page.wait_for_function(DRAWN, timeout=20000)
    open_zoom(page)
    page.wait_for_function("__ocdHdrPopupTexCache.map.size")
    page.wait_for_timeout(500)
    colors = colors_at(page, ZOOM)
    own_gpu_browser.new_browser_cdp_session().send("Browser.crashGpuProcess")
    page.wait_for_function("window.deviceLost")
    assert held
    for route in held:
        route.continue_()
    page.unroute("**/hires*")
    page.wait_for_timeout(500)
    page.evaluate("""async () => {
        const html = await (await fetch(location)).text();
        document.body.replaceChildren(document.createRange().createContextualFragment(html)); }""")
    page.wait_for_function(DRAWN, timeout=20000)
    open_zoom(page)
    page.wait_for_function("__ocdHdrPopupTexCache.map.size")
    assert_shows(page, ZOOM, colors)
