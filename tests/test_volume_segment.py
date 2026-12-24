"""Segment on a stack works on the slice on screen, and its cells go into the labels
of the whole stack."""

from __future__ import annotations

import base64
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import imageio.v2 as imageio
import numpy as np
import pytest

pytest.importorskip("fastapi")
tifffile = pytest.importorskip("tifffile")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.masks import color_new_cells  # noqa: E402
from ocdkit.viewer.plugins.base import SegmentationPlugin  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.plugins.threshold import plugin as threshold  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN, run_segmentation  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER  # noqa: E402

SHAPE = (11, 64, 80)
BAR = {z: slice(3 + 5 * z, 9 + 5 * z) for z in range(SHAPE[0])}   # its rows on slice z


@pytest.fixture(autouse=True)
def _plugins():
    REGISTRY.clear()
    REGISTRY.register(threshold)
    ACTIVE_PLUGIN.select("threshold")
    yield
    ACTIVE_PLUGIN.select(None)
    REGISTRY.clear()


class Page:
    """A session with a stack that has one bar per slice, lower on each."""

    def __init__(self, folder):
        stack = np.random.default_rng(0).integers(0, 50, SHAPE).astype(np.uint16)
        for z, rows in BAR.items():
            stack[z, rows, 10:30] = 3000
        self.path = folder / "bars.tif"
        tifffile.imwrite(self.path, stack)
        self.client = TestClient(create_app(), raise_server_exceptions=False)
        html = self.client.get("/").text
        self.session = re.search(r'"sessionId"\s*:\s*"([^"]+)"', html).group(1)
        assert self.post("open_image", path=str(self.path)).json()["config"]["isVolume"]

    @property
    def state(self):
        return SESSION_MANAGER.get(self.session)

    @property
    def labels(self):
        return self.state.current_mask_volume

    def post(self, route, **body):
        return self.client.post(f"/api/{route}", json={"sessionId": self.session, **body})

    def segment(self, z, axis=0, route="segment", **settings):
        r = self.post(route, volumeSlice=z, volumeAxis=axis, min_size=1, **settings)
        assert r.status_code == 200, r.text
        return r.json()


@pytest.fixture
def page(tmp_path):
    return Page(tmp_path)


def test_each_slice_gets_its_own_cells(page):
    expected = np.zeros(SHAPE, bool)
    for z in (1, 9):
        page.segment(z)
        expected[z, BAR[z], 10:30] = True
        assert np.array_equal(page.labels > 0, expected)
    assert page.labels[1].max() != page.labels[9].max()

    before = page.labels.copy()
    body = page.segment(10, axis=1)                # row 10 crosses the bar of slice 1 only
    assert np.array_equal(page.labels[:, 10] > 0, expected[:, 10])
    others = np.arange(SHAPE[1]) != 10
    assert np.array_equal(page.labels[:, others], before[:, others])
    assert page.labels[1, 10, 10] not in before
    # the answer holds the labels as they were written, and says which slice it is
    sent = np.frombuffer(base64.b64decode(body["mask"]), np.uint32).reshape(SHAPE[0], SHAPE[2])
    assert np.array_equal(sent, page.labels[:, 10])
    assert (body["volumeSlice"], body["volumeAxis"]) == (10, 1)
    assert {"canUndo", "canRedo"} <= body.keys()


def test_segmenting_a_slice_again_replaces_its_cells(page):
    page.segment(1)
    page.segment(9)
    page.segment(1)
    assert np.array_equal(page.labels[1] > 0, np.pad(np.ones((6, 20), bool), ((8, 50), (10, 50))))
    assert len(np.unique(page.labels)) == 3


def test_slices_segmented_at_the_same_time_all_keep_their_cells(page):
    """Two tabs of one browser share a session. A big stack makes the overlap likely."""
    REGISTRY.register(SegmentationPlugin(
        name="all", version="1", description="", widgets=[],
        run=lambda image, params: np.ones(image.shape, np.int32)))
    ACTIVE_PLUGIN.select("all")
    n = 6
    for _ in range(4):
        page.state.current_volume = np.ones((40, 512, 512), np.uint8)
        page.state.current_mask_volume = None
        start = threading.Barrier(n)

        def segment(z):
            start.wait(10)
            run_segmentation({"volumeSlice": z, "volumeAxis": 0}, state=page.state)

        with ThreadPoolExecutor(n) as pool:
            list(pool.map(segment, range(n)))
        assert sorted(page.labels[:n, 0, 0].tolist()) == list(range(1, n + 1))


def test_without_a_slice_the_one_last_shown_is_used(page):
    page.client.get(f"/api/volume_slice/{page.session}?z=2&axis=0")
    assert page.post("segment", min_size=1).status_code == 200
    assert np.flatnonzero(page.labels.any(axis=(1, 2))).tolist() == [2]


def test_rebuild_reuses_the_last_run_only_on_its_slice(page):
    calls, kept = [], {}

    def rebuild(params):
        assert not {"volumeSlice", "volumeAxis"} & params.keys()
        calls.append("resegment")
        return (kept["image"] > 100).astype(np.int32)

    def run(image, params):
        kept["image"] = image
        mask = rebuild(params)
        calls[-1] = f"run {image.shape}"
        return mask

    REGISTRY.register(SegmentationPlugin(name="model", version="1", description="", widgets=[],
                                         run=run, resegment=rebuild))
    ACTIVE_PLUGIN.select("model")
    page.segment(1)
    page.segment(1, route="resegment")
    page.segment(9, route="resegment")
    page.segment(9, axis=1, route="resegment")
    assert calls == ["run (64, 80)", "resegment", "run (64, 80)", "run (11, 80)"]
    assert np.array_equal(page.labels[9] > 0, np.pad(np.ones((6, 20), bool), ((48, 10), (10, 50))))


def test_nothing_is_written_when_another_stack_was_opened_meanwhile(page, tmp_path):
    other = tmp_path / "other.tif"
    tifffile.imwrite(other, np.zeros(SHAPE, np.uint8))

    def run(image, params):
        SESSION_MANAGER.set_image(page.state, other)
        return (image > 100).astype(np.int32)

    REGISTRY.register(SegmentationPlugin(name="slow", version="1", description="", widgets=[], run=run))
    ACTIVE_PLUGIN.select("slow")
    assert page.post("segment", volumeSlice=1, volumeAxis=0).status_code == 409
    assert page.state.current_path == other
    assert page.labels is None


def test_the_answer_says_that_the_last_cells_are_not_on_disk(page, monkeypatch):
    """As after a stroke: the labels are written a moment after each change."""
    def full_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")

    for route in ("segment", "resegment"):
        assert page.segment(1, route=route)["saveError"] is None
        with monkeypatch.context() as patch:
            patch.setattr(SESSION_MANAGER, "_write_mask_atomic", full_disk)
            assert not SESSION_MANAGER.flush_autosave(page.state)
            assert "No space left on device" in page.segment(2, route=route)["saveError"]
        assert SESSION_MANAGER.flush_autosave(page.state)


@pytest.mark.parametrize("current, expected", [
    (None, [2, 3, 4]), (0, [2, 3, 4]), (1, [2, 3, 4]),    # none, the eraser, and a cell of the stack
    (2, [3, 4, 5]), (3, [2, 4, 5]), (4, [2, 3, 5]), (9, [2, 3, 4]), (10**30, [2, 3, 4])])
def test_new_cells_leave_out_the_label_that_the_page_paints(page, current, expected):
    """A stroke made during the segmentation, or after it, is then a cell of its own."""
    def run(image, params):
        assert "currentLabel" not in params
        mask = np.zeros(image.shape, np.int32)
        mask[2:5, 2:5], mask[2:5, 8:20], mask[9:12, 2:5] = 1, 2, 3
        return mask

    page.segment(1)
    REGISTRY.register(SegmentationPlugin(name="three", version="1", description="", widgets=[], run=run))
    ACTIVE_PLUGIN.select("three")
    for route in ("segment", "resegment"):
        answer = page.segment(3, route=route, currentLabel=current)
        shown = np.frombuffer(base64.b64decode(answer["mask"]), np.uint32).reshape(SHAPE[1:])
        assert np.unique(page.labels[3]).tolist() == [0, *expected]
        assert np.array_equal(shown, page.labels[3])
        page.client.post(f"/api/undo/{page.session}")
    if current == 2:                                      # also on a stack without labels
        page.client.post(f"/api/undo/{page.session}")
        page.segment(3, currentLabel=2)
        assert np.unique(page.labels).tolist() == [0, 1, 3, 4]


@pytest.mark.parametrize("dtype, background, first, second", [
    ("int32", -1, 1, 2), ("int16", 0, 300, -7), ("float32", np.nan, 1, 2), ("int64", 0, 1, 2**32 + 1),
    ("uint32", 0, 5, 2**32 - 3), ("uint64", 0, 1, 2**40)])
def test_labels_of_a_plugin_never_wrap_around(page, dtype, background, first, second):
    """Negative ones are background, as in a mask file, and too high ones are renumbered."""
    def run(image, params):
        mask = np.full(image.shape, background, dtype)
        mask[2:5, 2:5], mask[2:5, 8:20] = first, second
        return mask

    REGISTRY.register(SegmentationPlugin(name="odd", version="1", description="", widgets=[], run=run))
    page.segment(1)
    page.segment(2)
    ACTIVE_PLUGIN.select("odd")
    before = page.labels[1:3].copy()
    answer = np.frombuffer(base64.b64decode(page.segment(0)["mask"]), np.uint32).reshape(SHAPE[1:])
    assert np.array_equal(page.labels[0], answer) and np.array_equal(page.labels[1:3], before)
    cells = [answer[2:5, 2:5], answer[2:5, 8:20]][:1 if second < 0 else 2]
    found = [int(np.unique(cell).item()) for cell in cells]
    assert np.count_nonzero(answer) == sum(cell.size for cell in cells)
    assert before.max() < min(found) and max(found) < 2**24 and len(set(found)) == len(cells)
    # the same on a 2D image
    imageio.imwrite(page.path.with_name("flat.png"), np.zeros(SHAPE[1:], np.uint8))
    page.post("open_image", path=str(page.path.with_name("flat.png")))
    flat = np.frombuffer(base64.b64decode(page.post("segment").json()["mask"]), np.uint32).reshape(SHAPE[1:])
    assert flat.max() < 2**24 and np.array_equal(flat > 0, answer > 0)


def test_high_labels_leave_room_for_new_cells(page):
    """The labels of a file can end at the highest one that the viewer supports."""
    mask = np.zeros(SHAPE, np.uint32)
    mask[0, 1, 1], mask[0, 5, 5] = 9, 2**24
    tifffile.imwrite(page.path.with_name("bars_masks.tif"), mask)
    page.post("open_image", path=str(page.path))
    page.segment(2)
    assert np.array_equal(page.labels[2] > 0, np.pad(np.ones((6, 20), bool), ((13, 45), (10, 50))))
    assert np.array_equal(page.labels[0] > 0, mask[0] > 0)


def test_no_label_left_for_a_new_cell_is_said_in_words(page):
    page.segment(1)
    page.client.post(f"/api/fill_label/{page.session}?label=1&target={2**24}&group=2")
    before = page.labels.copy()
    stroke = np.ones(SHAPE[1:], np.uint8).tobytes()
    label = int(before.max())
    for answer in (page.post("segment", volumeSlice=2, volumeAxis=0, min_size=1),
                   page.client.post(f"/api/paint_sphere/{page.session}?z=5&group=1", content=stroke),
                   page.client.post(f"/api/fill_label/{page.session}?label={label}&target={2**24 + 1}")):
        assert answer.status_code == 400, answer.text
        assert "Open the stack again" in answer.json()["detail"]
    assert np.array_equal(page.labels, before)
    SESSION_MANAGER.save_edited_mask(page.state)
    page.post("open_image", path=str(page.path))
    page.segment(2)                                # as the answer says


# -- colors ----------------------------------------------------------------


def _blocks(shape, size, first):
    """Touching blocks with one label each."""
    ids = [np.arange(n) // size for n in shape]
    grid = np.ravel_multi_index(np.meshgrid(*ids, indexing="ij"), [i[-1] + 1 for i in ids])
    return (grid + first).astype(np.uint32)


def test_new_cells_get_the_colors_of_the_full_computation():
    labels = np.concatenate([_blocks((2, 24, 24), 4, 1), _blocks((1, 24, 24), 3, 500)])
    labels[np.random.default_rng(1).random(labels.shape) < 0.2] = 0
    old = {int(k): int(k) % 4 + 1 for k in np.unique(labels[:2]) if k}
    new = [int(k) for k in np.unique(labels[2]) if k]

    class State:
        current_mask_volume, current_ncolor_volume, label_group = labels, None, dict(old)

    SESSION_MANAGER.ensure_ncolor(State)
    assert color_new_cells(labels, new, old) == State.label_group


def test_colors_of_a_new_slice_cost_no_pass_per_cell(page, monkeypatch):
    """One pass over the whole stack per new cell took 38 s for 225 cells."""
    REGISTRY.register(SegmentationPlugin(
        name="blocks", version="1", description="", widgets=[],
        run=lambda image, params: _blocks(image.shape, 5, 1)))
    ACTIVE_PLUGIN.select("blocks")
    page.segment(1)
    colors_url = f"/api/ncolor_map/{page.session}"
    before = page.client.get(colors_url).json()["groups"]

    def no_pass(*args, **kwargs):
        raise AssertionError("looked at the whole stack for one cell")

    monkeypatch.setattr("scipy.ndimage.binary_dilation", no_pass)
    for z in (2, 2):                               # the second run replaces the first
        page.segment(z)
        groups = np.array(page.client.get(colors_url).json()["groups"])
        colored = groups[page.labels]
        for axis in range(3):
            a, b = (np.moveaxis(v, axis, 0) for v in (page.labels, colored))
            touching = (a[1:] != a[:-1]) & (a[1:] > 0) & (a[:-1] > 0)
            assert not (touching & (b[1:] == b[:-1])).any()
        assert groups[:len(before)].tolist() == before     # other cells keep their color
