"""Dragging the slice slider keeps drawing slices, and ends on the one asked for."""
import numpy as np
import pytest

pytestmark = pytest.mark.e2e

DRAG = """async () => {
  const slider = document.getElementById('sliceInput');
  let shown = 0;
  const set = window.__viewerSetSliceRaw;
  window.__viewerSetSliceRaw = (...a) => { const ok = set(...a); if (ok) shown += 1; return ok; };
  const go = (z) => { slider.value = String(z); slider.dispatchEvent(new Event('change', { bubbles: true })); };
  const t0 = performance.now();
  for (let k = 0; performance.now() - t0 < 1500; k++) {
    await new Promise(requestAnimationFrame);
    go(1 + (k % 24));
  }
  const during = shown;
  go(18);
  await new Promise((r) => setTimeout(r, 800));
  return { during, labels: Array.from(new Set(window.__viewerGetMask())).sort() };
}"""


@pytest.mark.parametrize("with_labels", [False, True])
def test_drag_draws_while_moving(viewer_server, browser, tmp_path, monkeypatch, with_labels):
    import tifffile

    vol = np.random.default_rng(0).integers(0, 4000, (24, 300, 320), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "v.tif", vol)
    if with_labels:
        labels = np.zeros(vol.shape, np.uint8)
        labels[17, 40:80, 40:80] = 1                       # slice 18 only
        tifffile.imwrite(tmp_path / "v_masks.tif", labels)
    monkeypatch.setenv("OCDKIT_VIEWER_SAMPLE_IMAGE", str(tmp_path / "v.tif"))
    page = browser.new_context(viewport={"width": 1280, "height": 800}).new_page()    # (a new session)
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    page.goto(viewer_server["url"])
    page.wait_for_function("window.__viewerSetSliceRaw && document.getElementById('app').style.opacity === '1'")
    page.wait_for_timeout(500)
    requests.clear()
    got = page.evaluate(DRAG)
    page.context.close()
    assert got["during"] >= 8
    assert got["labels"] == ([0, 1] if with_labels else [0])
    assert not [u for u in requests if "/api/volume_slice/" in u]          # no PNG per slice
