"""The HDR choice survives a refresh: the 2D image layer's renderer starts with
HDR on and is created asynchronously (WebGPU), so a saved "off" applied while it
was starting must not be lost (the image came up in HDR with the chip off).

Needs Google Chrome (WebGPU in headless mode); the HDR display is simulated by
answering the `(dynamic-range: high)` media query.
"""
import json

import pytest

pytest.importorskip("playwright")

# Before any viewer script: report an HDR display, set the saved HDR choice, and
# keep each colormap renderer the page creates (window.__hdrRenderers), each one
# ready only after the saved choice has been applied.
_INIT = """(saved) => {
  const mm = window.matchMedia.bind(window);
  window.matchMedia = (q) => /dynamic-range:\\s*high/.test(q)
    ? { matches: true, media: q, onchange: null, addEventListener() {}, removeEventListener() {},
        addListener() {}, removeListener() {}, dispatchEvent() { return false; } }
    : mm(q);
  localStorage.setItem('ocdkit-hdr-v2', saved);
  let ci;
  Object.defineProperty(window, 'ColormapImage', {
    configurable: true,
    get() { return ci; },
    set(v) {
      const make = v.createColormapRenderer;
      v.createColormapRenderer = async function (...args) {
        // (a slow GPU start: the saved choice always arrives before it is ready)
        await new Promise((done) => setTimeout(done, 800));
        const r = await make.apply(this, args);
        (window.__hdrRenderers = window.__hdrRenderers || []).push(r);
        return r;
      };
      ci = v;
    },
  });
}"""


@pytest.fixture(scope="module")
def gpu_browser(playwright_instance):
    try:
        b = playwright_instance.chromium.launch(
            channel="chrome", headless=True, args=["--headless=new", "--enable-unsafe-webgpu"])
    except Exception as exc:  # Chrome not installed
        pytest.skip(f"Google Chrome unavailable: {exc}")
    yield b
    b.close()


@pytest.mark.parametrize("enabled", [False, True])
def test_saved_hdr_choice_reaches_the_image_layer(gpu_browser, viewer_server, enabled):
    # (dark theme: the light theme suspends HDR by design)
    ctx = gpu_browser.new_context(viewport={"width": 1280, "height": 800}, color_scheme="dark")
    saved = json.dumps({"enabled": enabled, "gain": 1})
    ctx.add_init_script(f"({_INIT})({json.dumps(saved)})")
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    try:
        pg.goto(viewer_server["url"])
        if not pg.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
            pytest.skip("no WebGPU adapter")
        pg.wait_for_function("() => window.OcdHdrUI && OcdHdrUI.available", timeout=20000)
        layer = "(window.__hdrRenderers || []).filter((r) => r.canvas && r.canvas.id === 'hdrCanvas')"
        pg.wait_for_function(f"() => {layer}.some((r) => r.backend === 'webgpu')", timeout=20000)
        pg.wait_for_timeout(1500)                    # (a late default would land by now)
        state = pg.evaluate(f"""() => ({{
          ui: OcdHdrUI.enabled && !OcdHdrUI.light,
          chip: document.getElementById('hdrToggle').checked,
          layer: OcdHdr.hdr,
          renderers: {layer}.map((r) => r._hdr),
        }})""")
        assert state["ui"] is enabled and state["chip"] is enabled, state
        assert state["layer"] is enabled, state
        assert state["renderers"] and all(h is enabled for h in state["renderers"]), state
        assert not errors, errors
    finally:
        ctx.close()
