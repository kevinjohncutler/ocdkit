"""Drawing in each label coloring mode (N-color, shuffled, sequential), in a real
browser, on a 2D image and on a 3D volume's slice view.

Strokes are real mouse drags on the canvas. Every test checks the labels that
end up stored, not only what is on screen:

* 2D image: the client owns the mask. N-color mode holds color groups; switching
  N-color off must turn them back into cell labels WITH the edits made meanwhile.
* 3D volume: the server owns the label volume. N-color strokes paint a color and
  merge by color; shuffled and sequential strokes write a cell label exactly. The
  slice must hold whatever the mode shows (groups or labels) on every slice.

Run: ``pytest tests/e2e/test_label_modes_drawing.py``
"""
from __future__ import annotations

import base64
import os
import socket
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pytest

ndimage = pytest.importorskip("scipy.ndimage")

MODES = ("ncolor", "shuffle", "sequential")
REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# page helpers
# ---------------------------------------------------------------------------

def _new_page(browser, url):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(url)
    pg.wait_for_load_state("networkidle", timeout=20000)
    pg._test_errors = errors
    return pg


def _mask(pg) -> np.ndarray:
    """The client's mask buffer (groups in N-color mode, labels otherwise)."""
    vals = pg.evaluate("() => Array.from(window.__VIEWER_DEBUG__.getMaskValues())")
    w, h = pg.evaluate("() => [imgWidth, imgHeight]")
    return np.asarray(vals, np.int64).reshape(h, w)


def _set_mode(pg, mode):
    pg.click(f"#labelColorMode [data-mode='{mode}']")
    want_ncolor = mode == "ncolor"
    pg.wait_for_function(f"() => nColorActive === {str(want_ncolor).lower()}", timeout=10000)
    if mode != "ncolor":
        pg.wait_for_function(f"() => labelShuffle === {str(mode == 'shuffle').lower()}", timeout=5000)


def _tool(pg, mode, diameter=None):
    if diameter is not None:
        pg.evaluate(f"() => setBrushDiameter({int(diameter)})")
    pg.evaluate(f"() => selectToolMode('{mode}')")


def _set_label(pg, value):
    pg.evaluate(f"() => applyCurrentLabel({int(value)})")


def _client_xy(pg, x, y):
    return pg.evaluate(
        """([x, y]) => { const r = document.getElementById('canvas').getBoundingClientRect();
                         const s = imageToScreen({ x, y }); return [r.left + s.x, r.top + s.y]; }""",
        [x + 0.5, y + 0.5])


def _stroke(pg, points):
    """A mouse drag through image pixel coordinates (x, y)."""
    xy = [_client_xy(pg, x, y) for x, y in points]
    pg.mouse.move(*xy[0])
    pg.mouse.down()
    for p in xy[1:]:
        pg.mouse.move(*p, steps=6)
    pg.mouse.up()
    pg.wait_for_timeout(150)


def _click(pg, x, y):
    pg.mouse.click(*_client_xy(pg, x, y))
    pg.wait_for_timeout(150)


def _segment_ids(img):
    out = np.zeros_like(img)
    nxt = 1
    for v in np.unique(img[img > 0]):
        comp, n = ndimage.label(img == v)
        for k in range(1, n + 1):
            out[comp == k] = nxt
            nxt += 1
    return out


def _same_partition(a, b):
    """a and b split the pixels into the same cells (labels may differ)."""
    if not np.array_equal(a > 0, b > 0):
        return False
    pairs = set(zip(a[a > 0].tolist(), b[b > 0].tolist()))
    return len(pairs) == len(set(a[a > 0].tolist())) == len(set(b[b > 0].tolist()))


# ---------------------------------------------------------------------------
# 2D image
# ---------------------------------------------------------------------------

def _labels_2d(w, h):
    m = np.zeros((h, w), np.uint32)
    m[10:40, 10:40] = 1          # A and B touch
    m[10:40, 40:70] = 2
    m[10:40, 100:130] = 3        # C stands alone
    m[60:90, 10:40] = 7          # D, a sparse label number
    return m


@pytest.fixture
def page2d(browser, viewer_server):
    pg = _new_page(browser, viewer_server["url"])
    w, h = pg.evaluate("() => [imgWidth, imgHeight]")
    if w < 140 or h < 120:
        pytest.skip(f"sample image {w}x{h} too small for the test layout")
    _set_mode(pg, "sequential")
    labels = _labels_2d(w, h)
    b64 = base64.b64encode(labels.astype("<u4").tobytes()).decode()
    pg.evaluate("""([b64, w, h]) => {
        applySegmentationMask({ mask: b64, width: w, height: h }, { forceInstanceMask: true });
        updateMaxLabelFromMask(); draw(); }""", [b64, w, h])
    assert np.array_equal(_mask(pg), labels)
    pg._labels = labels
    yield pg
    assert not pg._test_errors, pg._test_errors
    pg.context.close()


def test_2d_switching_modes_keeps_the_labels(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "ncolor")
    groups = _mask(pg)
    assert _same_partition(_segment_ids(groups), _segment_ids(labels))
    assert groups[20, 20] != groups[20, 50]                  # touching cells differ in color
    for mode in ("sequential", "shuffle", "sequential"):
        _set_mode(pg, mode)
        assert np.array_equal(_mask(pg), labels), mode       # labels come back unchanged


@pytest.mark.parametrize("mode", MODES)
def test_2d_save_writes_cell_labels_next_to_the_image(browser, viewer_server, tmp_path, mode):
    """Ctrl+S (or the Save button) writes the cells, not the N-color groups, and opening the image loads them."""
    tifffile = pytest.importorskip("tifffile")
    image = tmp_path / "cells.tif"
    tifffile.imwrite(image, (np.arange(120 * 160) % 251).astype(np.uint8).reshape(120, 160))
    pg = _new_page(browser, viewer_server["url"])

    def open_image():
        pg.evaluate("(path) => openImageByPath(path)", str(image))
        pg.wait_for_function("(path) => currentImagePath === path && imgWidth === 160", arg=str(image), timeout=15000)
        pg.wait_for_timeout(500)

    open_image()
    labels = _labels_2d(160, 120)
    b64 = base64.b64encode(labels.astype("<u4").tobytes()).decode()
    _set_mode(pg, "sequential")
    pg.evaluate("""([b64, w, h]) => {
        applySegmentationMask({ mask: b64, width: w, height: h }, { forceInstanceMask: true });
        updateMaxLabelFromMask(); draw(); }""", [b64, 160, 120])
    _set_mode(pg, mode)
    pg.evaluate("() => setViewOrientation(Math.PI / 2, true)")          # the view does not change what is saved
    pg.mouse.move(*_client_xy(pg, 20, 20))
    pg.keyboard.press("0")
    pg.keyboard.press("g")
    _click(pg, 20, 20)                                                  # remove cell A
    want = np.where(labels == 1, 0, labels)
    pg.keyboard.press("Control+s")
    pg.wait_for_function("() => document.getElementById('saveMasksStatus').textContent === 'Saved cells_masks.tif'", timeout=5000)
    assert pg.is_visible("#saveMasksStatus")
    assert np.array_equal(tifffile.imread(tmp_path / "cells_masks.tif"), want)
    pg.click("#saveStateButton")
    pg.wait_for_timeout(300)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cells.tif", "cells_masks.tif"]
    assert not pg._test_errors, pg._test_errors
    pg.context.close()
    # a new page finds the saved masks
    pg = _new_page(browser, viewer_server["url"])
    open_image()
    pg.wait_for_function("() => maskHasNonZero", timeout=5000)
    _set_mode(pg, "sequential")
    assert _same_partition(_mask(pg), want)
    pg.context.close()


def test_2d_save_downloads_the_masks_of_a_picked_file(browser, viewer_server, tmp_path):
    """The file picker uploads the image, so there is no folder to save in: Save downloads the masks."""
    tifffile = pytest.importorskip("tifffile")
    image = tmp_path / "picked.tif"
    tifffile.imwrite(image, (np.arange(120 * 160) % 251).astype(np.uint8).reshape(120, 160))
    pg = _new_page(browser, viewer_server["url"])
    with pg.expect_file_chooser() as chooser:
        pg.evaluate("() => { selectImageFile(); }")
    chooser.value.set_files(str(image))
    pg.wait_for_function("() => imgWidth === 160 && String(currentImagePath).endsWith('picked.tif')", timeout=15000)
    pg.wait_for_timeout(500)
    labels = _labels_2d(160, 120)
    pg.evaluate("""([b64, w, h]) => {
        applySegmentationMask({ mask: b64, width: w, height: h }, { forceInstanceMask: true });
        updateMaxLabelFromMask(); draw(); }""", [base64.b64encode(labels.astype("<u4").tobytes()).decode(), 160, 120])
    with pg.expect_download(timeout=8000) as download:
        pg.click("#saveStateButton")
    assert download.value.suggested_filename == "picked_masks.tif"
    saved = tifffile.imread(download.value.path())
    assert _same_partition(saved, labels)
    assert not pg._test_errors, pg._test_errors
    pg.context.close()


@pytest.mark.parametrize("mode", MODES)
def test_2d_removing_one_cell_and_undo(page2d, mode):
    """0, then G, then a click removes the cell under the cursor and nothing else; one undo brings it back."""
    pg = page2d
    _set_mode(pg, mode)
    before = _mask(pg)
    pg.mouse.move(*_client_xy(pg, 20, 20))
    pg.keyboard.press("0")
    pg.keyboard.press("g")
    _click(pg, 20, 20)                                       # cell A, which touches B
    want = before.copy()
    want[10:40, 10:40] = 0
    assert np.array_equal(_mask(pg), want)
    pg.keyboard.press("Control+z")
    pg.wait_for_timeout(150)
    assert np.array_equal(_mask(pg), before)


@pytest.mark.parametrize("mode", ["shuffle", "sequential"])
def test_2d_label_mode_stroke_paints_the_label(page2d, mode):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, mode)
    _tool(pg, "draw", diameter=5)
    _set_label(pg, 7)
    _stroke(pg, [(25, 50), (90, 50)])                        # empty row below A and B
    m = _mask(pg)
    assert (m[50, 28:88] == 7).all()
    unchanged = labels > 0
    assert np.array_equal(m[unchanged], labels[unchanged])
    _set_mode(pg, "ncolor")                                  # and the round trip keeps it
    _set_mode(pg, mode)
    assert np.array_equal(_mask(pg), m)


def test_2d_ncolor_stroke_extends_the_cell_it_touches(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "ncolor")
    g_a = int(_mask(pg)[20, 20])
    _tool(pg, "draw", diameter=5)
    _set_label(pg, g_a)
    _stroke(pg, [(25, 30), (25, 55)])                        # from inside A down into empty space
    painted = _mask(pg)[42:54, 23:28] == g_a
    assert painted.all()
    _set_mode(pg, "sequential")
    m = _mask(pg)
    assert (m[42:54, 23:28] == 1).all(), "the stroke must join cell A, not vanish or become a new cell"
    for lab in (2, 3, 7):
        assert np.array_equal(m == lab, labels == lab), lab


def test_2d_ncolor_isolated_stroke_becomes_a_new_cell(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "ncolor")
    g_a = int(_mask(pg)[20, 20])
    _tool(pg, "draw", diameter=5)
    _set_label(pg, g_a)
    _stroke(pg, [(100, 70), (125, 70)])                      # far from every cell
    _set_mode(pg, "sequential")
    m = _mask(pg)
    new = np.unique(m[69:72, 103:122])
    assert len(new) == 1 and int(new[0]) not in (0, 1, 2, 3, 7)
    assert np.array_equal(m[labels > 0], labels[labels > 0])


def test_2d_ncolor_erase_survives_switch_off(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "ncolor")
    _tool(pg, "erase", diameter=7)
    _stroke(pg, [(105, 25), (125, 25)])                      # through cell C
    _set_mode(pg, "sequential")
    m = _mask(pg)
    assert (m[24:27, 108:122] == 0).all()
    assert (m[12:18, 105:125] == 3).all()                    # the rest of C keeps its label
    assert np.array_equal(m == 1, labels == 1) and np.array_equal(m == 7, labels == 7)


def test_2d_ncolor_undo_then_switch_off_is_the_original(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "ncolor")
    g_a = int(_mask(pg)[20, 20])
    _tool(pg, "draw", diameter=5)
    _set_label(pg, g_a)
    _stroke(pg, [(25, 30), (25, 55)])
    pg.evaluate("() => undo()")
    _set_mode(pg, "sequential")
    assert np.array_equal(_mask(pg), labels)


def test_2d_picker_and_fill_follow_the_mode(page2d):
    pg, labels = page2d, page2d._labels
    _set_mode(pg, "sequential")
    _tool(pg, "picker")
    _click(pg, 115, 25)
    assert pg.evaluate("() => currentLabel") == 3            # the cell label
    _tool(pg, "fill")
    _click(pg, 50, 25)                                       # fill cell B with label 3
    m = _mask(pg)
    assert (m[labels == 2] == 3).all() and (m[labels == 1] == 1).all()
    _set_mode(pg, "ncolor")
    groups = _mask(pg)
    _tool(pg, "picker")
    _click(pg, 115, 25)
    assert pg.evaluate("() => currentLabel") == int(groups[25, 115])   # the color group


# ---------------------------------------------------------------------------
# 3D volume (slice view)
# ---------------------------------------------------------------------------

_BRUSH_DIM_JS = """() => { const g = document.getElementById('brushDimRow'), r = g.getBoundingClientRect();
  const bs = [...g.querySelectorAll('[data-brush]')];
  return { w: r.width, h: r.height, opacity: +getComputedStyle(g).opacity, disabled: bs.map((b) => b.disabled),
    icon: bs.map((b) => +getComputedStyle(b.querySelector('.seg-icon')).opacity) }; }"""


def test_2d_brush_dimension_toggle_grays_out_only_3d(page2d):
    """2D data has no 3D brush: the toggle keeps its place in the brush row (no
    gap) and only the 3D segment is disabled, with its icon faded."""
    _tool(page2d, "draw")
    st = page2d.evaluate(_BRUSH_DIM_JS)
    assert st["w"] > 0 and st["h"] > 0 and st["opacity"] == 1, st
    assert st["disabled"] == [False, True], st
    assert st["icon"][0] == 1 and st["icon"][1] < 1, st


def _free_port():
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _viewer_server(home):
    """A viewer server on the built-in 3D sample, in its own process with
    ``home`` as HOME (the samples and their autosaved edits are written under it)."""
    port = _free_port()
    env = dict(os.environ, HOME=str(home), PYTHONPATH=os.pathsep.join(
        [str(REPO / "src"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep))
    # the server's output goes to a file: an unread pipe fills up and blocks it
    log = open(home / "server.log", "wb")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "ocdkit.viewer", "serve", "--host", "127.0.0.1",
         "--port", str(port), "--no-reload", "--sample", "3d"],
        env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with closing(socket.create_connection(("127.0.0.1", port), timeout=0.5)):
                    break
            except OSError:
                if proc.poll() is not None:
                    raise RuntimeError((home / "server.log").read_text(errors="replace"))
                time.sleep(0.2)
        else:
            raise RuntimeError("viewer server did not start")
        yield f"http://127.0.0.1:{port}/"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.fixture(scope="module")
def volume_server(tmp_path_factory):
    with _viewer_server(tmp_path_factory.mktemp("home")) as url:
        yield url


_SERVER_SLICE = """async ([kind, z]) => {
  const sid = window.__VIEWER_CONFIG__.sessionId;
  if (z === null) z = parseInt(ViewerUI.getSliderInputs('sliceSlider')[0].value, 10);
  const r = await fetch(`/api/mask_slice/${sid}?z=${z}&axis=0&kind=${kind}&t=${Date.now()}`);
  const dt = r.headers.get('X-Mask-Dtype') || 'uint8';
  const buf = await r.arrayBuffer();
  const a = dt === 'uint32' ? new Uint32Array(buf) : dt === 'uint16' ? new Uint16Array(buf) : new Uint8Array(buf);
  return Array.from(a);
}"""


def _server_slice(pg, kind, z=None):
    w, h = pg.evaluate("() => [imgWidth, imgHeight]")
    return np.asarray(pg.evaluate(_SERVER_SLICE, [kind, z]), np.int64).reshape(h, w)


def _wait_synced(pg, timeout=10.0):
    """Wait until the client slice equals the server slice of the mode's kind."""
    deadline = time.time() + timeout
    while True:
        kind = "group" if pg.evaluate("() => nColorActive") else "instance"
        srv, cli = _server_slice(pg, kind), _mask(pg)
        if np.array_equal(srv, cli):
            return srv
        if time.time() > deadline:
            raise AssertionError(f"client slice never matched the server's {kind} slice "
                                 f"({int((srv != cli).sum())} pixels differ)")
        pg.wait_for_timeout(150)


def _show_slice(pg, z):
    pg.fill("#sliceInput", str(z + 1))
    pg.press("#sliceInput", "Enter")
    pg.wait_for_function(f"() => ViewerUI.getSliderInputs('sliceSlider')[0].value === '{z}'", timeout=5000)
    pg.wait_for_timeout(300)


def _empty_spot(inst, r):
    d = ndimage.distance_transform_edt(inst == 0)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    assert d[y, x] > r + 4, "no room for a stroke on this slice"
    return int(x), int(y)


def _cell_center(inst, lab):
    d = ndimage.distance_transform_edt(inst == lab)
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return int(x), int(y), float(d[y, x])


@pytest.fixture
def page3d(browser, volume_server):
    pg = _new_page(browser, volume_server)
    pg.wait_for_function("window.__viewerMaskApplied === true", timeout=30000)
    _set_mode(pg, "ncolor")
    _wait_synced(pg)
    yield pg
    assert not pg._test_errors, pg._test_errors
    pg.context.close()


def _undo_all(pg):
    for _ in range(50):
        if not pg.evaluate("() => window.__viewerVolumeCanUndo()"):
            break
        pg.evaluate("() => window.__viewerVolumeUndo()")
        pg.wait_for_timeout(100)


@pytest.mark.parametrize("mode", MODES)
def test_volume_slice_holds_what_the_mode_shows_on_every_slice(page3d, mode):
    pg = page3d
    _set_mode(pg, mode)
    _wait_synced(pg)
    depth = int(pg.evaluate("() => ViewerUI.getSliderInputs('sliceSlider')[0].max")) + 1
    for z in (depth // 4, depth // 2 + 3):
        _show_slice(pg, z)
        _wait_synced(pg)
        assert pg.evaluate("() => nColorActive") == (mode == "ncolor"), "a slice change must not switch the mode"


@pytest.mark.parametrize("mode", ["shuffle", "sequential"])
def test_volume_label_mode_strokes(page3d, mode):
    pg = page3d
    _set_mode(pg, mode)
    before = _wait_synced(pg)
    new_label = pg.evaluate("() => currentLabel")
    assert new_label > before.max(), "switching to labels starts a new cell"
    _tool(pg, "draw", diameter=5)
    try:
        # 1. a new cell in empty space
        x, y = _empty_spot(before, 3)
        _stroke(pg, [(x - 4, y), (x + 4, y)])
        inst = _wait_synced(pg)
        assert (inst[y, x - 3:x + 4] == new_label).all()
        assert np.array_equal(inst[before > 0], before[before > 0])
        groups = pg.evaluate("""async (l) => {   // (the server may assign it a moment later)
          for (let i = 0; i < 25; i++) {
            const g = (await (await fetch('/api/ncolor_map/' + window.__VIEWER_CONFIG__.sessionId)).json()).groups;
            if (g.length > l && g[l] > 0) return g;
            await new Promise((r) => setTimeout(r, 200));
          }
          return (await (await fetch('/api/ncolor_map/' + window.__VIEWER_CONFIG__.sessionId)).json()).groups;
        }""", new_label)
        assert len(groups) > new_label and groups[new_label] > 0, "a new label gets a color group"
        # 2. an existing label painted across another cell: exactly that label, no color merge
        labs = [int(v) for v in np.unique(before) if v > 0]
        big = sorted(labs, key=lambda l: -_cell_center(before, l)[2])
        dst, src = big[0], big[1]
        cx, cy, r = _cell_center(before, src)
        _set_label(pg, dst)
        _stroke(pg, [(cx, cy), (cx + 1, cy)])
        inst = _wait_synced(pg)
        assert inst[cy, cx] == dst
        assert (inst == src).any(), "the rest of the other cell keeps its label"
        # 3. erase
        _tool(pg, "erase", diameter=5)
        _stroke(pg, [(x - 4, y), (x + 4, y)])
        inst = _wait_synced(pg)
        assert (inst[y, x - 3:x + 4] == 0).all()
        # 4. undo brings the erased stroke back
        pg.evaluate("() => window.__viewerVolumeUndo()")
        inst = _wait_synced(pg)
        assert (inst[y, x - 3:x + 4] == new_label).all()
    finally:
        _undo_all(pg)


def test_volume_label_mode_3d_brush_paints_a_ball_of_the_label(page3d):
    pg = page3d
    _set_mode(pg, "sequential")
    before = _wait_synced(pg)
    z = int(pg.evaluate("() => ViewerUI.getSliderInputs('sliceSlider')[0].value"))
    lab = pg.evaluate("() => currentLabel")
    pg.click("#brushDimRow [data-brush='3']")
    _tool(pg, "draw", diameter=7)
    try:
        x, y = _empty_spot(before, 4)
        _stroke(pg, [(x, y), (x + 1, y)])
        _wait_synced(pg)
        for dz in (-2, 2):
            assert _server_slice(pg, "instance", z + dz)[y, x] == lab, dz
    finally:
        pg.click("#brushDimRow [data-brush='2']")
        _undo_all(pg)


def test_volume_brush_dimension_toggle_is_live(page3d):
    _tool(page3d, "draw")
    st = page3d.evaluate(_BRUSH_DIM_JS)
    assert st["w"] > 0 and st["disabled"] == [False, False] and st["icon"] == [1, 1], st


def test_volume_ncolor_stroke_merges_by_color(page3d):
    pg = page3d
    inst = _server_slice(pg, "instance")
    groups = _wait_synced(pg)
    labs = [int(v) for v in np.unique(inst) if v > 0]
    lab = max(labs, key=lambda l: _cell_center(inst, l)[2])
    cx, cy, r = _cell_center(inst, lab)
    edge_x = cx + int(np.argmin(inst[cy, cx:] == lab))        # the first pixel right of the cell
    _tool(pg, "draw", diameter=3)
    _set_label(pg, int(groups[cy, cx]))
    try:
        _stroke(pg, [(cx, cy), (edge_x + 1, cy)])
        _wait_synced(pg)
        after = _server_slice(pg, "instance")
        assert (after[cy, cx:edge_x + 1] == lab).all(), "an N-color stroke from a cell extends that cell"
    finally:
        _undo_all(pg)


def test_volume_picker_and_fill_follow_the_mode(page3d):
    pg = page3d
    _set_mode(pg, "sequential")
    inst = _wait_synced(pg)
    labs = sorted((int(v) for v in np.unique(inst) if v > 0), key=lambda l: -_cell_center(inst, l)[2])
    a, b = labs[0], labs[1]
    ax, ay, _ = _cell_center(inst, a)
    bx, by, _ = _cell_center(inst, b)
    _tool(pg, "picker")
    _click(pg, ax, ay)
    pg.wait_for_function(f"() => currentLabel === {a}", timeout=5000)
    try:
        _tool(pg, "fill")
        _click(pg, bx, by)                                    # merge cell b into a
        after = _wait_synced(pg)
        assert after[by, bx] == a and not (after == b).any()
    finally:
        _undo_all(pg)
    _set_mode(pg, "ncolor")
    groups = _wait_synced(pg)
    _tool(pg, "picker")
    _click(pg, ax, ay)
    pg.wait_for_function(f"() => currentLabel === {int(groups[ay, ax])}", timeout=5000)


def test_volume_switching_carries_the_current_label(page3d):
    pg = page3d
    _set_mode(pg, "sequential")
    inst = _wait_synced(pg)
    lab = max((int(v) for v in np.unique(inst) if v > 0), key=lambda l: _cell_center(inst, l)[2])
    _set_label(pg, lab)
    _set_mode(pg, "ncolor")
    groups = _wait_synced(pg)
    cx, cy, _ = _cell_center(inst, lab)
    assert pg.evaluate("() => currentLabel") == int(groups[cy, cx]), "N-color picks up the cell's color"


# ---------------------------------------------------------------------------
# 3D view (the WebGPU render): picker, fill, and the eraser brush
# ---------------------------------------------------------------------------
# Painting new labels on the render is off (only the eraser brushes there), so
# these cover the tools that act on the render. They need WebGPU, which the
# bundled Chromium lacks: they use the installed Google Chrome and skip without it.

@pytest.fixture(scope="module")
def gpu_browser(playwright_instance):
    try:
        b = playwright_instance.chromium.launch(
            channel="chrome", headless=True, args=["--headless=new", "--enable-unsafe-webgpu"])
    except Exception as exc:  # Chrome not installed
        pytest.skip(f"Google Chrome unavailable: {exc}")
    yield b
    b.close()


_VOLUME_COUNTS = """async () => {
  const sid = window.__VIEWER_CONFIG__.sessionId;
  const depth = ViewerUI.getSliderInputs('sliceSlider')[0].max | 0;
  const counts = {};
  for (let z = 0; z <= depth; z++) {
    const r = await fetch(`/api/mask_slice/${sid}?z=${z}&axis=0&kind=instance&t=${Date.now()}`);
    const dt = r.headers.get('X-Mask-Dtype') || 'uint8';
    const buf = await r.arrayBuffer();
    const a = dt === 'uint32' ? new Uint32Array(buf) : dt === 'uint16' ? new Uint16Array(buf) : new Uint8Array(buf);
    for (const v of a) if (v) counts[v] = (counts[v] || 0) + 1;
  }
  return counts;
}"""


def _volume_counts(pg):
    return {int(k): int(v) for k, v in pg.evaluate(_VOLUME_COUNTS).items()}


def _cells_on_screen(pg, n=4):
    """Screen points on the rendered cells: the centers of the saturated blobs
    in the middle of the canvas (the panels sit at the sides)."""
    import imageio.v3 as iio
    from skimage import measure
    img = iio.imread(pg.screenshot(), extension=".png")[..., :3].astype(int)
    sat = img.max(-1) - img.min(-1) > 80
    sat[:, :260] = False
    sat[:, -260:] = False
    lab = measure.label(sat)
    pts = []
    for r in sorted(measure.regionprops(lab), key=lambda r: -r.area)[:n]:
        d = ndimage.distance_transform_edt(lab == r.label)
        y, x = np.unravel_index(np.argmax(d), d.shape)
        pts.append((float(x), float(y)))
    return pts


def _pick_3d(pg, xy):
    pg.evaluate("() => selectToolMode('picker')")
    pg.mouse.click(*xy)
    pg.wait_for_timeout(600)
    return pg.evaluate("() => currentLabel")


def test_3d_view_tools_follow_the_mode(gpu_browser, volume_server):
    pg = _new_page(gpu_browser, volume_server)
    try:
        pg.wait_for_function("window.__viewerMaskApplied === true", timeout=30000)
        if not pg.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
            pytest.skip("no WebGPU adapter")
        _set_mode(pg, "sequential")
        pg.click("#viewModePanel [data-view='3d']")
        pg.wait_for_timeout(3000)
        cells = _cells_on_screen(pg)
        assert len(cells) >= 2, "no cells found on the 3D render"
        counts = _volume_counts(pg)
        groups = pg.evaluate("async () => (await (await fetch('/api/ncolor_map/' + window.__VIEWER_CONFIG__.sessionId)).json()).groups")

        # picker: the cell label in sequential mode, its color group in N-color mode
        la = _pick_3d(pg, cells[0])
        lb = _pick_3d(pg, cells[1])
        assert la in counts and lb in counts and la != lb
        _set_mode(pg, "ncolor")
        assert _pick_3d(pg, cells[0]) == groups[la]
        _set_mode(pg, "sequential")

        # fill: merge the second cell into the first cell's label
        assert _pick_3d(pg, cells[0]) == la
        pg.evaluate("() => selectToolMode('fill')")
        pg.mouse.click(*cells[1])
        pg.wait_for_timeout(1000)
        after = _volume_counts(pg)
        moved = counts[lb] - after.get(lb, 0)
        assert moved > 0 and after[la] == counts[la] + moved
        assert {k: v for k, v in after.items() if k not in (la, lb)} == \
               {k: v for k, v in counts.items() if k not in (la, lb)}

        # eraser brush on the render: only that cell loses voxels
        pg.evaluate("() => { setBrushDiameter(6); selectToolMode('erase'); }")
        x, y = cells[0]
        pg.mouse.move(x - 4, y)
        pg.mouse.down()
        pg.mouse.move(x + 4, y, steps=6)
        pg.mouse.up()
        pg.wait_for_timeout(1000)
        erased = _volume_counts(pg)
        assert erased.get(la, 0) < after[la]
        assert all(erased.get(k, 0) == v for k, v in after.items() if k != la)
        assert not pg._test_errors, pg._test_errors
    finally:
        _undo_all(pg)
        pg.context.close()


def _hue(rgb):
    from skimage.color import rgb2hsv
    return float(rgb2hsv(np.asarray(rgb, float).reshape(1, 1, 3) / 255.0)[0, 0, 0])


def _hue_gap(a, b):
    d = abs(a - b) % 1.0
    return min(d, 1.0 - d)


def _screen_rgb(pg, pts, r=2):
    import imageio.v3 as iio
    img = iio.imread(pg.screenshot(), extension=".png")[..., :3].astype(float)
    return [img[int(y) - r:int(y) + r + 1, int(x) - r:int(x) + r + 1].reshape(-1, 3).mean(0) for x, y in pts]


def test_3d_view_colors_follow_the_mode(gpu_browser, volume_server):
    """The 3D render draws each cell in the color the 2D view gives it: by cell
    label in the shuffled and sequential modes (so cells that share an N-color
    group come apart), by color group in N-color mode."""
    pg = _new_page(gpu_browser, volume_server)
    try:
        pg.wait_for_function("window.__viewerMaskApplied === true", timeout=30000)
        if not pg.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
            pytest.skip("no WebGPU adapter")
        _set_mode(pg, "ncolor")
        pg.click("#viewModePanel [data-view='3d']")
        pg.wait_for_timeout(3000)
        cells = _cells_on_screen(pg, n=6)
        assert len(cells) >= 3, "too few cells on the 3D render"
        counts = _volume_counts(pg)
        groups = pg.evaluate("async () => (await (await fetch('/api/ncolor_map/' + window.__VIEWER_CONFIG__.sessionId)).json()).groups")
        _set_mode(pg, "sequential")
        picked = {}
        for xy in cells:                                     # (one cell can show as two blobs)
            picked.setdefault(_pick_3d(pg, xy), xy)
        labels, cells = list(picked), list(picked.values())
        assert all(l in counts for l in labels) and len(labels) >= 3

        for mode in ("sequential", "ncolor", "shuffle", "sequential"):
            _set_mode(pg, mode)
            pg.evaluate("() => selectToolMode('draw')")
            pg.wait_for_timeout(1200)
            held = set(pg.evaluate("() => Array.from(new Set(window.__volumeMode.gpu()._labHost))")) - {0}
            want = {groups[l] for l in counts} if mode == "ncolor" else set(counts)
            assert held == want, (mode, held, want)          # the texture holds groups or labels
            pal = pg.evaluate("() => Array.from(window.__viewerLabelPalette())")
            for l, rgb in zip(labels, _screen_rgb(pg, cells)):
                v = groups[l] if mode == "ncolor" else l
                e = 1 + (v - 1) % 1023                       # ViewerColormap.paletteIndex
                ref = pal[4 * e: 4 * e + 3]
                assert _hue_gap(_hue(rgb), _hue(ref)) < 0.06, (mode, l, v, rgb.round(), ref)
        assert not pg._test_errors, pg._test_errors
    finally:
        pg.context.close()


def test_2d_sample_opens_with_its_masks(browser, tmp_path):
    """The 2D version of the 3D sample sits in the same folder with its _masks
    file; switching to it loads those labels (groups in N-color mode), and the
    coloring modes then work on it as on any 2D image."""
    import tifffile
    with _viewer_server(tmp_path) as url:
        pg = _new_page(browser, url)
        try:
            pg.wait_for_function("window.__viewerMaskApplied === true", timeout=30000)
            d = tmp_path / ".ocdkit" / "samples"
            labels = tifffile.imread(d / "sample3d_v1_2d_masks.tif").astype(np.uint32)
            pg.evaluate("(p) => ViewerFileNav.requestImageChange({ path: p })", str(d / "sample3d_v1_2d.tif"))
            pg.wait_for_function("() => window.__VIEWER_CONFIG__.imageName === 'sample3d_v1_2d.tif'"
                                 " && typeof maskHasNonZero !== 'undefined' && maskHasNonZero", timeout=30000)
            _set_mode(pg, "sequential")
            pg.wait_for_timeout(500)
            assert np.array_equal(_mask(pg), labels)
            _set_mode(pg, "ncolor")
            pg.wait_for_timeout(500)
            groups = _mask(pg)
            assert ((groups > 0) == (labels > 0)).all()
            for lab in set(np.unique(labels)) - {0}:          # one color group per cell
                assert len(np.unique(groups[labels == lab])) == 1
            _set_mode(pg, "shuffle")
            pg.wait_for_timeout(500)
            assert np.array_equal(_mask(pg), labels)
            assert not pg._test_errors, pg._test_errors
        finally:
            pg.context.close()


_SPREAD_JS = """() => {
  const labels = Array.from(sequentialLabelSlots() || []);
  const pal = window.__viewerLabelPalette();
  const rows = labels.map((l) => {
    const t = getLabelColorFraction(l);
    const want = ViewerColormap.getColormapColorAtT(t, labelColormap).slice(0, 3).map(Math.round);
    const e = ViewerColormap.paletteIndex(l);
    return { l, t, want, got: [pal[4 * e], pal[4 * e + 1], pal[4 * e + 2]] };
  });
  return { labels, rows, current: currentLabel, shuffle: labelShuffle, offset: nColorHueOffset,
           cyclic: ViewerColormap.colormapHasOffset(labelColormap) };
}"""


def _assert_spread(pg, present):
    """The label modes spread the image's labels (and the label being drawn)
    evenly over the whole colormap: the i-th of n at i/n of a cyclic map (plus
    the hue offset). Sequential keeps label order; shuffled reorders the same
    colors."""
    got = pg.evaluate(_SPREAD_JS)
    assert got["labels"] == sorted(set(present) | {got["current"]} - {0}), got["labels"]
    for r in got["rows"]:
        assert np.abs(np.subtract(r["got"], r["want"])).max() <= 1, r   # the palette holds them
    n = len(got["rows"])
    i = np.arange(n)
    even = ((i / n + got["offset"]) % 1.0) if got["cyclic"] else (i / max(n - 1, 1))
    ts = np.array([r["t"] for r in got["rows"]])
    if got["shuffle"]:
        assert np.allclose(np.sort(ts), np.sort(even)), (ts, even)
    else:
        assert np.allclose(ts, even), (ts, even)
    return got


def test_2d_sequential_spreads_the_labels_over_the_colormap(browser, tmp_path):
    """The 2D sample's six cells span the whole sinebow cycle in sequential mode,
    shuffled mode reorders those same six colors, and the spread follows the
    labels as they change."""
    import tifffile
    with _viewer_server(tmp_path) as url:
        pg = _new_page(browser, url)
        try:
            pg.wait_for_function("window.__viewerMaskApplied === true", timeout=30000)
            d = tmp_path / ".ocdkit" / "samples"
            labels = tifffile.imread(d / "sample3d_v1_2d_masks.tif").astype(np.uint32)
            pg.evaluate("(p) => ViewerFileNav.requestImageChange({ path: p })", str(d / "sample3d_v1_2d.tif"))
            pg.wait_for_function("() => window.__VIEWER_CONFIG__.imageName === 'sample3d_v1_2d.tif'"
                                 " && typeof maskHasNonZero !== 'undefined' && maskHasNonZero", timeout=30000)
            _set_mode(pg, "sequential")
            pg.wait_for_timeout(500)
            present = set(np.unique(labels).tolist()) - {0}
            _set_label(pg, min(present))
            _assert_spread(pg, present)
            _set_mode(pg, "shuffle")
            pg.wait_for_timeout(300)
            shuffled = _assert_spread(pg, present)
            assert [r["t"] for r in shuffled["rows"]] != sorted(r["t"] for r in shuffled["rows"])
            _set_mode(pg, "sequential")
            pg.wait_for_timeout(300)
            # a stroke of a new label adds it to the spread
            new = max(present) + 1
            _set_label(pg, new)
            _tool(pg, "draw", 6)
            h, w = labels.shape
            ys, xs = np.nonzero(labels == 0)
            y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
            _stroke(pg, [(x, y), (x + 2, y)])
            pg.wait_for_timeout(300)
            assert new in set(np.unique(_mask(pg)).tolist())
            _assert_spread(pg, present | {new})
            assert not pg._test_errors, pg._test_errors
        finally:
            pg.context.close()


def test_volume_label_modes_spread_all_of_the_volumes_labels(page3d):
    """A volume's slice holds only some cells, but the label modes spread every
    label of the volume, so a cell keeps its color from slice to slice."""
    pg = page3d
    _set_mode(pg, "sequential")
    _wait_synced(pg)
    counts = _volume_counts(pg)
    for mode in ("sequential", "shuffle"):
        _set_mode(pg, mode)
        _wait_synced(pg)
        first = _assert_spread(pg, set(counts))
        for z in (0, 3):
            _show_slice(pg, z)
            assert _assert_spread(pg, set(counts))["rows"] == first["rows"]
    assert not pg._test_errors, pg._test_errors
