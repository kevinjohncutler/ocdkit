"""static_page(): the viewer as one file, with no server behind it."""

from __future__ import annotations

import io
import re

import imageio.v3 as iio
import numpy as np
import pytest
import tifffile

from ocdkit.viewer.assets import static_page
from ocdkit.viewer.session import SESSION_MANAGER

ADDRESS = "http://viewer.invalid/"
LABELS = "Array.from(cellLabels())"


@pytest.fixture(scope="module")
def html():
    return static_page("My viewer")


@pytest.fixture
def context(browser, html):
    context = browser.new_context(viewport={"width": 430, "height": 860}, has_touch=True)
    context.asked = []

    def answer(route):
        if route.request.url == ADDRESS:
            return route.fulfill(body=html, content_type="text/html; charset=utf-8")
        context.asked.append(route.request.url)
        return route.abort()

    context.route(re.compile("^http"), answer)
    yield context
    context.close()


def start(context):
    page = context.new_page()
    page.set_default_timeout(10000)
    page.errors = []
    page.on("pageerror", lambda error: page.errors.append(str(error)))
    page.goto(ADDRESS)
    ready(page)
    return page


def ready(page):
    page.wait_for_function("window.__viewerImagePending === false && ViewerState.isReady()")


def choose(page, path):
    """Open a file as a user does, and wait for its picture."""
    with page.expect_file_chooser() as chooser:
        page.evaluate("() => { window.opened = null; ViewerFileNav.selectImageFile().then((ok) => { window.opened = ok; }); }")
    chooser.value.set_files(str(path))
    page.wait_for_function("window.opened !== null")
    if page.evaluate("window.opened"):
        ready(page)
        return True
    return False


def paint(page, points, touch=False):
    box = page.locator("#canvas").bounding_box()
    at = [(box["x"] + x * box["width"], box["y"] + y * box["height"]) for x, y in points]
    page.mouse.move(*at[0])
    page.mouse.down()
    for point in at[1:]:
        page.mouse.move(*point, steps=8)
    page.mouse.up()


def saved(page):
    page.wait_for_function("ViewerState.isStateDirty() === false")


RNG = np.random.default_rng(0)
WAVES = np.add.outer(np.arange(61), np.arange(83)) * 37 % 251 + RNG.integers(0, 5, (61, 83))
COLOR = RNG.integers(0, 255, (40, 50, 3), np.uint8)
HOLES = np.where(WAVES > 200, np.nan, WAVES / 7).astype("f4")
HOLES[3, 4], HOLES[5, 6] = np.inf, -np.inf


def tiff(array, **options):
    return lambda path: tifffile.imwrite(path, array, **options)


FILES = {
    "u8.tif": tiff(WAVES.astype("u1")),
    "u16.tif": tiff((WAVES * 200).astype("u2")),
    "u16_big_endian.tif": tiff((WAVES * 200).astype("u2"), byteorder=">"),
    "u16_bigtiff.tif": tiff((WAVES * 200).astype("u2"), bigtiff=True),
    "u16_zlib.tif": tiff((WAVES * 200).astype("u2"), compression="zlib", predictor=True),
    "u16_lzw_tiles.tif": tiff((WAVES * 200).astype("u2"), compression="lzw", predictor=True, tile=(16, 32)),
    "u16_strips.tif": tiff((WAVES * 200).astype("u2"), rowsperstrip=7, compression="zlib"),
    "u8_packbits.tif": tiff((WAVES // 40).astype("u1"), compression="packbits"),
    "i16.tif": tiff((WAVES * 90 - 9000).astype("i2")),
    "f32_zlib.tif": tiff((WAVES / 7).astype("f4"), compression="zlib", predictor=True),
    "holes.tif": tiff(HOLES),
    "constant.tif": tiff(np.full((30, 40), 7, "u2")),
    "one_channel.tif": tiff((WAVES * 200).astype("u2")[None, ..., None], photometric="minisblack"),
    "color.tif": tiff(COLOR, photometric="rgb"),
    "planes.tif": tiff(np.moveaxis(COLOR, -1, 0), photometric="rgb", planarconfig="separate"),
    "u8.png": lambda path: iio.imwrite(path, WAVES.astype("u1")),
    "u16.png": lambda path: iio.imwrite(path, (WAVES * 200).astype("u2")),
    "color.png": lambda path: iio.imwrite(path, COLOR),
    "i64.npy": lambda path: np.save(path, WAVES.astype("i8")),
    "f64.npy": lambda path: np.save(path, WAVES / 3),
}


def test_files_look_as_they_do_with_the_server(context, tmp_path):
    page = start(context)
    for name, write in FILES.items():
        write(tmp_path / name)
        assert choose(page, tmp_path / name), name
        expected, is_rgb, is_volume, source = SESSION_MANAGER._load_image_from_path(tmp_path / name)
        assert not is_volume
        height, width = expected.shape[:2]
        assert page.evaluate("[imgHeight, imgWidth, currentImageName]") == [height, width, name]
        pixels = np.array(page.evaluate("Array.from(originalImageData.data)"), np.uint8).reshape(height, width, 4)
        np.testing.assert_array_equal(pixels[..., :3], expected[..., :3] if is_rgb else np.repeat(expected[..., None], 3, -1), name)
        if source is None:
            assert page.evaluate("sourceU16") is None
        else:
            np.testing.assert_array_equal(np.array(page.evaluate("Array.from(sourceU16)")).reshape(height, width), source[0], name)
            assert page.evaluate("sourceValueRange") == pytest.approx(source[1])
    assert page.errors == [] and context.asked == []


def test_edits_stay_on_the_device(context, tmp_path):
    for name, factor in (("a.tif", 200), ("b.tif", 100)):
        tifffile.imwrite(tmp_path / name, (WAVES * factor).astype("u2"))
    page = start(context)
    assert page.title() == "My viewer"
    assert choose(page, tmp_path / "a.tif")
    paint(page, [(0.4, 0.45), (0.6, 0.45)])
    paint(page, [(0.4, 0.55), (0.6, 0.55)])
    labels = page.evaluate(LABELS)
    assert sum(map(bool, labels)) > 20
    page.wait_for_function("nColorActive")      # (the engine runs in a worker made of blobs)
    page.evaluate("ViewerNColor.color(new Uint32Array([1, 1, 0, 2, 2, 0]), 3, 2).then(({ n }) => { window.groups = n; })")
    page.wait_for_function("window.groups >= 1")

    # another image, which has none of them, and back
    assert choose(page, tmp_path / "b.tif")
    assert not any(page.evaluate(LABELS))
    assert page.evaluate("ViewerFileNav.navigateDirectory(-1)")
    ready(page)
    assert page.evaluate("currentImageName") == "a.tif" and page.evaluate(LABELS) == labels

    # the page is opened again: the same image, its edits, and the steps to undo
    page.reload()
    ready(page)
    assert page.evaluate("currentImageName") == "a.tif" and page.evaluate(LABELS) == labels
    page.evaluate("undo()")
    fewer = page.evaluate(LABELS)
    assert 0 < sum(map(bool, fewer)) < sum(map(bool, labels))
    page.evaluate("redo()")
    assert page.evaluate(LABELS) == labels
    saved(page)

    # Save makes a file, which any program reads
    with page.expect_download() as download:
        page.evaluate("saveLabels()")
    assert download.value.suggested_filename == "a_masks.tif"
    with open(download.value.path(), "rb") as file:
        mask = tifffile.imread(io.BytesIO(file.read()))
    assert mask.shape == WAVES.shape and mask.ravel().tolist() == labels
    assert page.errors == [] and context.asked == []


def test_edits_of_another_window_are_not_replaced(context, tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", (WAVES * 200).astype("u2"))
    first = start(context)
    assert choose(first, tmp_path / "a.tif")
    second = start(context)
    paint(first, [(0.4, 0.45), (0.6, 0.45)])
    saved(first)
    paint(second, [(0.4, 0.55), (0.6, 0.55)])
    second.locator('[data-notice="unsaved-edits"]').wait_for()
    assert "another window" in second.locator('[data-notice="unsaved-edits"]').inner_text()


FOLDER = """(input, files) => {
  const picked = new DataTransfer();
  files.forEach(([name, bytes]) => picked.items.add(new File([new Uint8Array(bytes)], name)));
  input.files = picked.files;
  input.dispatchEvent(new Event('change'));
}"""


@pytest.mark.parametrize("shape", [(40, 50), (60, 80)], ids=["another size", "the same size"])
def test_the_label_file_is_that_of_the_image_on_the_page(context, tmp_path, shape):
    """The last file of a folder cannot be opened: the page stays on its image, and another one was read"""
    tifffile.imwrite(tmp_path / "a.tif", (WAVES[:60, :80] * 200).astype("u2"))
    tifffile.imwrite(tmp_path / "m.tif", (WAVES[:shape[0], :shape[1]] * 100).astype("u2"))
    tifffile.imwrite(tmp_path / "z.tif", np.zeros((9, 20, 30), "u2"), photometric="minisblack")
    page = start(context)
    assert choose(page, tmp_path / "a.tif")
    paint(page, [(0.4, 0.45), (0.6, 0.45)])
    labels = page.evaluate(LABELS)
    with page.expect_file_chooser() as chooser:
        page.evaluate("() => { window.opened = null; ViewerFileNav.selectImageFolder().then((ok) => { window.opened = ok; }); }")
    chooser.value.element.evaluate(FOLDER, [[name, list((tmp_path / name).read_bytes())] for name in ("m.tif", "z.tif")])
    page.wait_for_function("window.opened !== null")
    assert page.evaluate("[window.opened, currentImageName]") == [False, "a.tif"]
    with page.expect_download() as download:
        page.evaluate("saveLabels()")
    assert download.value.suggested_filename == "a_masks.tif"
    mask = tifffile.imread(download.value.path())
    assert mask.shape == (60, 80) and mask.ravel().tolist() == labels and any(labels)
    assert page.errors == []


# (the next read of the edits stops, as when the system ends the connection to the database)
ONE_READ_FAILS = """() => {
  const { get } = IDBObjectStore.prototype;
  IDBObjectStore.prototype.get = function (key) {
    const request = get.call(this, key);
    if (this.name === 'edits') {
      IDBObjectStore.prototype.get = get;
      this.transaction.abort();
    }
    return request;
  };
}"""


def test_edits_that_cannot_be_read_are_not_replaced(context, tmp_path):
    for name, factor in (("a.tif", 200), ("b.tif", 100)):
        tifffile.imwrite(tmp_path / name, (WAVES * factor).astype("u2"))
    page = start(context)
    assert choose(page, tmp_path / "a.tif")
    paint(page, [(0.4, 0.45), (0.6, 0.45)])
    labels = page.evaluate(LABELS)
    assert choose(page, tmp_path / "b.tif")
    page.evaluate(ONE_READ_FAILS)
    assert page.evaluate("ViewerFileNav.navigateDirectory(-1)")
    ready(page)
    paint(page, [(0.4, 0.55), (0.6, 0.55)])
    page.wait_for_timeout(1500)                     # (longer than a save waits)
    page.reload()
    ready(page)
    now = page.evaluate(LABELS)
    assert page.evaluate("currentImageName") == "a.tif"
    assert all(new for new, old in zip(now, labels) if old) and any(labels)


@pytest.mark.parametrize("refusal", [
    "Object.defineProperty(window, 'indexedDB', { value: undefined })",
    "IDBFactory.prototype.open = () => { throw new DOMException('denied', 'SecurityError'); }",
])
def test_a_browser_that_keeps_nothing_has_no_unread_edits(context, refusal):
    context.add_init_script(refusal)
    page = start(context)
    page.wait_for_timeout(300)
    assert page.locator("[data-notice='unreadable-edits']").count() == 0
    assert page.errors == []


def test_what_it_cannot_open_is_said(context, tmp_path):
    page = start(context)
    tifffile.imwrite(tmp_path / "stack.tif", np.zeros((9, 20, 30), "u2"), photometric="minisblack")
    (tmp_path / "text.tif").write_text("no image")
    for name, reason in (("stack.tif", "3D stacks"), ("text.tif", "not known")):
        assert not choose(page, tmp_path / name)
        text = page.locator('[data-notice="local-image"]').inner_text()
        assert name in text and reason in text
        assert page.evaluate("currentImageName") == "Sample Image"
    assert page.errors == []


# (fingers 11 and 12, and the pen 21)
TOUCH = """([type, points]) => {
  const canvas = document.getElementById('canvas'), box = canvas.getBoundingClientRect();
  points.forEach(([id, x, y]) => canvas.dispatchEvent(new PointerEvent(type, {
    pointerId: id, pointerType: id === 21 ? 'pen' : 'touch', isPrimary: id === 11, bubbles: true, cancelable: true, button: type === 'pointermove' ? -1 : 0,
    buttons: type === 'pointerup' ? 0 : 1, clientX: box.left + x * box.width, clientY: box.top + y * box.height })));
}"""


def test_a_finger_draws_only_when_it_may(context, tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", (WAVES * 200).astype("u2"))
    page = start(context)
    assert choose(page, tmp_path / "a.tif")

    def touch(*steps):
        for kind, *points in steps:
            page.evaluate(TOUCH, [f"pointer{kind}", points])
            page.wait_for_timeout(30)

    def view():
        return page.evaluate("[viewState.scale, viewState.offsetX, viewState.offsetY]")

    def painted():
        return sum(map(bool, page.evaluate(LABELS)))

    drag = [("down", (11, 0.4, 0.5)), ("move", (11, 0.5, 0.5)), ("move", (11, 0.6, 0.5)), ("up", (11, 0.6, 0.5))]
    before = view()
    touch(*drag)
    assert painted() == 0 and view() != before      # it moves the image

    page.locator("#brushPanel .pane-icon").tap()
    page.locator(".finger-draw-toggle").tap()
    before = view()
    touch(*drag)
    count = painted()
    assert count > 10 and view() == before
    touch(("down", (11, 0.5, 0.42)), ("up", (11, 0.5, 0.42)))
    assert painted() > count                        # a tap is a dot

    # two fingers zoom and leave nothing behind, also when the first one had begun to draw
    count, before = painted(), view()
    touch(("down", (11, 0.4, 0.6)), ("move", (11, 0.44, 0.6)), ("down", (12, 0.6, 0.6)),
          ("move", (11, 0.3, 0.6), (12, 0.7, 0.6)), ("up", (11, 0.3, 0.6), (12, 0.7, 0.6)))
    assert painted() == count and view()[0] > before[0]

    # a tap with the color picker takes the label under it
    page.evaluate("selectToolMode('picker'); currentLabel = 77")
    at = page.evaluate("""() => { const i = cellLabels().findIndex(Boolean), p = imageToScreen({ x: i % imgWidth + 0.5, y: Math.floor(i / imgWidth) + 0.5 });
      const box = document.getElementById('canvas').getBoundingClientRect(); return [p.x / box.width, p.y / box.height]; }""")
    touch(("down", (11, *at)), ("up", (11, *at)))
    assert page.evaluate("currentLabel") != 77
    page.reload()
    ready(page)
    assert page.evaluate("document.getElementById('fingerDrawToggle').checked")
    assert page.errors == []


@pytest.fixture
def drawn(context, tmp_path):
    """An image with one stroke, and touch(*steps) to use fingers and the pen on it"""
    tifffile.imwrite(tmp_path / "a.tif", (WAVES * 200).astype("u2"))
    page = start(context)
    assert choose(page, tmp_path / "a.tif")
    paint(page, [(0.4, 0.45), (0.6, 0.45)])
    page.painted = lambda: sum(map(bool, page.evaluate(LABELS)))

    def touch(*steps, wait=30):
        for kind, *points in steps:
            page.evaluate(TOUCH, [f"pointer{kind}", points])
            page.wait_for_timeout(wait)

    page.touch = touch
    assert page.painted() > 10
    return page


def test_a_tap_fills(drawn):
    drawn.evaluate("() => { selectToolMode('fill'); currentLabel = (maskValues.find(Boolean) || 0) + 1; }")
    label, count = drawn.evaluate("currentLabel"), drawn.painted()
    at = drawn.evaluate("""() => { const i = maskValues.findIndex(Boolean), p = imageToScreen({ x: i % imgWidth + 0.5, y: Math.floor(i / imgWidth) + 0.5 });
      const box = document.getElementById('canvas').getBoundingClientRect(); return [p.x / box.width, p.y / box.height]; }""")
    box = drawn.locator("#canvas").bounding_box()
    drawn.touchscreen.tap(box["x"] + at[0] * box["width"], box["y"] + at[1] * box["height"])
    assert drawn.errors == [] and drawn.evaluate("touchPointers.size") == 0
    assert drawn.evaluate("(label) => maskValues.filter((l) => l === label).length", label) == count


def test_a_pinch_takes_back_only_its_own_stroke(drawn):
    drawn.evaluate("document.getElementById('fingerDrawToggle').checked = true")
    labels = drawn.evaluate(LABELS)
    paint(drawn, [(0.4, 0.55), (0.6, 0.55)])
    drawn.evaluate("undo()")
    # it begins to draw, and it begins beside the image, where there is nothing to draw on
    for first in ([(0.4, 0.5), (0.44, 0.5)], [(0.4, 0.02), (0.44, 0.02)]):
        drawn.touch(("down", (11, *first[0])), ("move", (11, *first[1])), wait=0)
        assert drawn.evaluate("isPainting")
        drawn.touch(("down", (12, 0.6, 0.5)), ("up", (11, *first[1]), (12, 0.6, 0.5)), wait=0)
        assert drawn.evaluate(LABELS) == labels
        assert drawn.evaluate("[ViewerHistory.getUndoStack().length, isPainting, touchPointers.size]") == [1, False, 0]
    drawn.evaluate("redo()")                        # (the steps to do again are still there)
    assert drawn.painted() > sum(map(bool, labels))
    assert drawn.errors == []


@pytest.mark.parametrize("wait", [0, 300], ids=["at once", "later"])
def test_every_stroke_of_the_pen_and_a_finger_can_be_undone(drawn, wait):
    drawn.evaluate("document.getElementById('fingerDrawToggle').checked = true")
    before = drawn.painted()
    # a finger rests on the image while the pen draws, and is lifted first
    drawn.touch(("down", (11, 0.3, 0.6)))
    drawn.touch(("down", (21, 0.4, 0.55)), ("move", (21, 0.6, 0.55)), ("up", (11, 0.3, 0.6)), ("up", (21, 0.6, 0.55)))
    assert drawn.painted() > before + 10
    # a finger draws when the pen comes
    drawn.touch(("down", (11, 0.4, 0.4)), ("move", (11, 0.5, 0.4)), wait=0)
    drawn.wait_for_timeout(wait)
    drawn.touch(("down", (21, 0.4, 0.5)), ("move", (21, 0.6, 0.5)), ("up", (21, 0.6, 0.5)), ("up", (11, 0.5, 0.4)))
    assert drawn.evaluate("[isPainting, touchPointers.size]") == [False, 0]
    for _ in range(6):
        drawn.evaluate("undo()")
    assert drawn.painted() == 0 and drawn.errors == []


IPHONE = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
          "Version/26.0 Mobile/15E148 Safari/604.1")


@pytest.fixture
def webkit(playwright_instance):
    try:
        browser = playwright_instance.webkit.launch()
    except Exception as exc:  # not installed
        pytest.skip(str(exc).splitlines()[0])
    yield browser
    browser.close()


def test_panes_on_an_iphone(webkit, html):
    """The panes start as icons. An open one is whole, and its sliders show their values."""
    context = webkit.new_context(viewport={"width": 381, "height": 670}, has_touch=True, is_mobile=True, user_agent=IPHONE, reduced_motion="reduce")
    context.route(re.compile("^http"), lambda route: route.fulfill(body=html, content_type="text/html"))
    page = start(context)
    assert page.locator(".side-panel > .panel-section:visible:not(.panel-collapsed)").count() == 0
    assert not page.locator("#systemInfoPanel").is_visible()
    for pane in ("intensityPanel", "brushPanel", "labelStylePanel"):
        page.locator(f"#{pane} .pane-icon").tap()
        ends = page.evaluate("""(id) => { const p = document.getElementById(id), a = p.getBoundingClientRect(), b = p.parentElement.getBoundingClientRect();
          return [a.right, b.right, innerWidth]; }""", pane)
        assert ends == sorted(ends)
        # the number of a slider is beside it
        numbers = page.evaluate("""(id) => [...document.querySelectorAll(`#${id} .slider-row > .slider[data-slider-type="single"]`)].filter((s) => s.offsetParent).map((s) => {
          const a = s.getBoundingClientRect(), n = s.parentElement.querySelector('.number-field input').getBoundingClientRect();
          return [n.width, n.left - a.right, Math.abs(n.top + n.bottom - a.top - a.bottom) / 2]; })""", pane)
        assert all(width > 30 and beside >= 0 and off < 2 for width, beside, off in numbers), (pane, numbers)
        page.locator(f"#{pane} .pane-icon").tap()
    page.locator("#labelStylePanel .pane-icon").tap()
    knobs = page.evaluate("""() => [...document.querySelectorAll('#labelStylePanel .slider-native')].filter((s) => s.offsetParent).map((s) => {
      const i = s.querySelector('input'), k = s.querySelector('.slider-native-knob').getBoundingClientRect(), b = s.getBoundingClientRect();
      return [(i.value - i.min) / (i.max - i.min), (k.left + k.width / 2 - b.left) / b.width]; })""")
    assert knobs and all(abs(value - place) < 0.15 for value, place in knobs)
    # The row icons are one column, the bars begin on one line, and all icons are as strong as the buttons. It is so when
    # the pane opens for the first time, although it had no size when the page measured its rows, and it stays so.
    rows = """() => { const p = document.getElementById('labelStylePanel'), mid = (e) => { const b = e.getBoundingClientRect(); return b.left + b.width / 2; };
      const icons = [...p.querySelectorAll('.control-heading--icon:not(.pane-icon)')].filter((e) => e.offsetParent);
      return { icons: icons.map((e) => mid(e.querySelector('svg:not([hidden])'))), strength: icons.map((e) => +getComputedStyle(e).opacity),
        bars: ['#maskStyleToggle', '.slider-native', '.dropdown', '#labelColorMode'].map((s) => p.querySelector(s).getBoundingClientRect().left) }; }"""
    first = page.evaluate(rows)
    assert len(first["icons"]) == 5 and max(first["icons"]) - min(first["icons"]) < 1 and max(first["bars"]) - min(first["bars"]) < 1.5, first
    assert set(first["strength"]) == {1}
    page.evaluate("() => { document.body.appendChild(document.createElement('div')); return new Promise((done) => setTimeout(done, 100)); }")      # (the page measures again)
    assert page.evaluate(rows) == first
    assert page.errors == []
    context.close()


@pytest.mark.parametrize("density", (1, 3))
def test_the_affinity_graph_can_be_seen_on_every_screen(browser, html, tmp_path, density):
    """Its lines are as wide and as opaque on a dense screen, and stand out from a white image."""
    iio.imwrite(tmp_path / "white.png", np.full((40, 40), 255, np.uint8))
    context = browser.new_context(viewport={"width": 430, "height": 860}, has_touch=True, device_scale_factor=density)
    context.route(re.compile("^http"), lambda route: route.fulfill(body=html, content_type="text/html; charset=utf-8"))
    try:
        page = start(context)
        choose(page, tmp_path / "white.png")
        page.evaluate("""() => {
          setSegMode('affinity', { silent: true });
          const labels = new Uint32Array(imgWidth * imgHeight).fill(1);
          applySegmentationMask({ mask: ViewerState.base64FromUint8(new Uint8Array(labels.buffer)) });
          rebuildLocalAffinityGraph();
        }""")

        def profile(shown, zoom):      # from the middle of a pixel to the middle of the next but one, a quarter of a pixel below
            page.evaluate("""([shown, zoom]) => {
              showAffinityGraph = shown;
              viewState.scale = zoom;
              setOffsetForImagePoint({ x: 20, y: 20.75 }, { x: 215, y: 430 });
              draw();
            }""", [shown, zoom])
            page.wait_for_timeout(200)
            clip = {"x": 215 - zoom, "y": 430, "width": 2 * zoom, "height": 1}
            return iio.imread(page.screenshot(clip=clip))[0, :, :3].astype(int).sum(1)

        change = profile(True, 40) - profile(False, 40)
        lines = np.flatnonzero(change > 0.6 * change.max())
        longest = max(len(run) for run in np.split(lines, np.flatnonzero(np.diff(lines) > 1) + 1))
        assert change.max() > 30 and longest >= 0.6 * density
        assert change.min() < (-30 if density > 1 else 0)      # the dark edge, weaker around a thin line
        faint = profile(True, 12) - profile(False, 12)
        assert abs(faint).max() > 0.5 * abs(change).max()
        assert page.errors == []
    finally:
        context.close()
