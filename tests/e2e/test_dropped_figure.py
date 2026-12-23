"""A figure in the page after the server dropped its full-size images."""
import time

import numpy as np
import pytest

from ocdkit.plot.image_grid import image_grid
from ocdkit.tileserve import server


@pytest.fixture(scope="module", autouse=True)
def tile_server():
    yield server.ensure_server()
    server.reset_server()


def make_figure(**kwargs):
    """The HTML of a figure of two images, and the id of its source."""
    y, x = np.indices((600, 600))
    image = np.stack([np.hypot(y - 300, x - c) < 150 for c in (200, 300, 400)], -1)
    if kwargs.get("hdr"):
        image = (image * (y / 700)[..., None]).astype(np.float32)
    else:
        image = image.astype(np.uint8) * 255
    known = set(server._SOURCES)
    figure = image_grid([image, image[::-1].copy()], **kwargs)
    (sid,) = set(server._SOURCES) - known
    deadline = time.time() + 20                         # the images are attached by threads
    while time.time() < deadline and {"hires0", "hires1"} - set(server._SOURCES[sid].attachments):
        time.sleep(0.02)
    return figure._repr_mimebundle_()["text/html"], sid


def zoomed(page):
    """Open the first image, and return the width of the shown picture and the note."""
    page.locator(".fig-tile").first.click()
    page.wait_for_function("document.querySelector('.ocd-zoom-overlay').classList.contains('active')")
    page.wait_for_timeout(700)
    return page.evaluate("""() => {
        const popup = document.querySelector('.ocd-zoom-overlay');
        const shown = [...popup.querySelectorAll('img')].filter(e => e.style.display !== 'none');
        const note = popup.querySelector('.ocd-zoom-note');
        return [shown.map(e => e.naturalWidth), note && note.textContent];
    }""")


@pytest.fixture
def page_of(browser):
    context = browser.new_context(viewport={"width": 900, "height": 600})

    def go(html):
        page = context.new_page()
        page.set_content(f"<!DOCTYPE html><body>{html}</body>")
        return page

    yield go
    context.close()


def test_zoom_of_a_dropped_figure_shows_the_small_picture_and_a_note(page_of):
    html, sid = make_figure()
    server.drop(sid)
    (width,), note = zoomed(page_of(html))
    assert 0 < width < 600
    assert "Run the cell again" in note


def test_zoom_after_the_browser_lost_the_full_size_image_too(page_of):
    html, sid = make_figure()
    page = page_of(html)
    page.wait_for_selector(".fig-tile[data-hires-ready]", state="attached")
    server.drop(sid)
    page.context.new_cdp_session(page).send("Network.clearBrowserCache")
    (width,), note = zoomed(page)
    assert 0 < width < 600
    assert "Run the cell again" in note


def test_zoom_of_a_kept_figure_is_sharp_and_has_no_note(page_of):
    html, _ = make_figure()
    page = page_of(html)
    page.wait_for_selector(".fig-tile[data-hires-ready]", state="attached")
    assert zoomed(page) == [[600], None]


def test_dropped_hdr_figure_shows_its_small_picture(playwright_instance, viewer_server):
    try:
        chrome = playwright_instance.chromium.launch(
            channel="chrome", headless=True, args=["--headless=new", "--enable-unsafe-webgpu"])
    except Exception as e:                              # noqa: BLE001 - Chrome is not installed
        pytest.skip(f"needs Google Chrome: {e}")
    try:
        page = chrome.new_page(viewport={"width": 900, "height": 600})
        page.goto(viewer_server["url"])                 # WebGPU needs a page with an address
        if not page.evaluate("navigator.gpu && navigator.gpu.requestAdapter().then(a => !!a)"):
            pytest.skip("needs WebGPU")
        html, sid = make_figure(hdr=True)
        server.drop(sid)
        page.set_content(f"<!DOCTYPE html><body>{html}</body>")
        page.wait_for_function("""() => { const all = [...document.querySelectorAll('image[data-hdr="1"]')];
            return document.querySelector('canvas') && all.length && all.every(e => e.style.opacity !== '0'); }""",
                               timeout=10000)
        (width,), note = zoomed(page)
        assert 0 < width < 600 and "Run the cell again" in note
    finally:
        chrome.close()
