"""A plugin keeps the network output of its last run, and a rebuild may use it only
for the image that this run was on."""

from __future__ import annotations

import base64
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("fastapi")
imageio = pytest.importorskip("imageio.v2")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.plugins.base import SegmentationPlugin  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN, run_segmentation  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER  # noqa: E402

SHAPE = (48, 40)


class Model:
    """Works like a model plugin: ``resegment`` sees only what the last run kept."""

    def __init__(self, name="model"):
        self.calls: list[str] = []
        self.output = None
        self.running = self.most_at_once = 0
        self.delay = 0.0
        self.error = None
        self.plugin = SegmentationPlugin(
            name=name, version="1", description="", widgets=[], run=self.run,
            resegment=self.resegment,
            relabel_from_affinity=lambda mask, spatial, steps: mask)

    def run(self, image, params):
        self.calls.append("run")
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        try:
            self.output = np.asarray(image)
            time.sleep(self.delay)
            if self.error is not None:
                raise self.error
            return self._mask(), {"affinityGraph": {"width": 1, "height": 1, "steps": [],
                                                    "encoded": "of the last run"}}
        finally:
            self.running -= 1

    def resegment(self, params):
        self.calls.append("resegment")
        return self._mask()

    def _mask(self):
        gray = self.output if self.output.ndim == 2 else self.output[..., 0]
        return (gray > 100).astype(np.int32)


@pytest.fixture
def model():
    REGISTRY.clear()
    made = Model()
    REGISTRY.register(made.plugin)
    ACTIVE_PLUGIN.select("model")
    yield made
    ACTIVE_PLUGIN.select(None)
    REGISTRY.clear()


@pytest.fixture
def app(model):
    return create_app()


class Browser:
    """One user with their own session."""

    def __init__(self, app):
        self.client = TestClient(app, raise_server_exceptions=False)
        page = self.client.get("/").text
        self.session = re.search(r'"sessionId"\s*:\s*"([^"]+)"', page).group(1)

    def post(self, route, **body):
        return self.client.post(f"/api/{route}", json={"sessionId": self.session, **body})

    def open(self, path):
        assert self.post("open_image", path=str(path)).status_code == 200

    def cells(self, route, **body):
        r = self.post(route, **body)
        assert r.status_code == 200, r.text
        mask = np.frombuffer(base64.b64decode(r.json()["mask"]), np.uint32)
        return mask.reshape(SHAPE) > 0


@pytest.fixture
def images(tmp_path):
    """Two images of the same size, and the cells in each."""
    cells = {"a": np.zeros(SHAPE, bool), "b": np.zeros(SHAPE, bool)}
    cells["a"][4:14, 5:15] = True
    cells["b"][30:44, 20:36] = True
    paths = {name: tmp_path / f"{name}.png" for name in cells}
    for name, path in paths.items():
        imageio.imwrite(path, (cells[name] * 200).astype(np.uint8))
    return paths, cells


def test_rebuild_after_another_users_run(app, model, images):
    paths, cells = images
    one, two = Browser(app), Browser(app)
    one.open(paths["a"]), two.open(paths["b"])
    assert np.array_equal(one.cells("segment"), cells["a"])
    assert np.array_equal(two.cells("segment"), cells["b"])
    assert np.array_equal(one.cells("resegment"), cells["a"])
    assert np.array_equal(two.cells("segment", mode="recompute"), cells["b"])


def test_rebuild_after_opening_another_image(app, model, images):
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    user.cells("segment")
    user.open(paths["b"])
    assert np.array_equal(user.cells("resegment"), cells["b"])
    assert model.calls == ["run", "run"]


def test_rebuild_of_the_same_image_stays_fast(app, model, images):
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    user.cells("segment")
    for _ in range(2):
        assert np.array_equal(user.cells("resegment"), cells["a"])
    assert model.calls == ["run", "resegment", "resegment"]


def test_rebuild_after_a_one_shot_run(app, model, images):
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    user.cells("segment")
    png = io.BytesIO()
    imageio.imwrite(png, (cells["b"] * 200).astype(np.uint8), format="png")
    r = user.client.post("/api/plugins/model/segment",
                         json={"image": base64.b64encode(png.getvalue()).decode()})
    assert r.status_code == 200
    assert np.array_equal(user.cells("resegment"), cells["a"])


def test_rebuild_after_a_failed_run_and_a_plugin_change(app, model, images):
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    user.cells("segment")
    model.error = RuntimeError("out of memory")
    assert user.post("segment").status_code == 500
    model.error = None
    user.cells("resegment")
    assert model.calls == ["run", "run", "run"]
    other = Model("other")
    REGISTRY.register(other.plugin)
    ACTIVE_PLUGIN.select("other")
    assert np.array_equal(user.cells("resegment"), cells["a"])
    assert other.calls == ["run"]


def test_runs_take_turns(app, model, images):
    paths, cells = images
    users = {name: Browser(app) for name in ("a", "b")}
    for name, user in users.items():
        user.open(paths[name])
    model.delay = 0.05
    start = threading.Barrier(2)

    def segment(name):
        start.wait(10)
        state = SESSION_MANAGER.get(users[name].session)
        mask = np.frombuffer(base64.b64decode(run_segmentation(state=state)["mask"]), np.uint32)
        return np.array_equal(mask.reshape(SHAPE) > 0, cells[name])

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(segment, users)) == [True, True]
    assert model.most_at_once == 1


def test_run_for_an_image_that_is_no_longer_open(app, model, images):
    """Two tabs of one browser share a session, and the other one opened image b."""
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    assert np.array_equal(user.cells("segment", image_path=str(paths["a"])), cells["a"])
    user.open(paths["b"])
    for route in ("segment", "resegment"):
        r = user.post(route, image_path=str(paths["a"]))
        assert r.status_code == 409
        assert "b.png" in r.json()["detail"]
    assert np.array_equal(user.cells("segment", image_path=str(paths["b"])), cells["b"])


def test_run_when_one_of_two_tabs_shows_the_sample_image(app, model, images):
    paths, _ = images
    user = Browser(app)
    SESSION_MANAGER.set_image(SESSION_MANAGER.get(user.session), None)
    assert user.post("segment", image_path="").status_code == 200
    r = user.post("segment", image_path=str(paths["a"]))
    assert r.status_code == 409 and "sample image" in r.json()["detail"]
    user.open(paths["a"])
    r = user.post("segment", image_path="")
    assert r.status_code == 409 and "a.png" in r.json()["detail"]


def test_relabel_returns_the_graph_it_was_given(app, model, images):
    paths, cells = images
    user = Browser(app)
    user.open(paths["a"])
    user.cells("segment")
    user.open(paths["b"])
    encode = lambda array: base64.b64encode(array.tobytes()).decode()  # noqa: E731
    height, width = SHAPE
    graph = {"width": width, "height": height, "steps": [[0, 1]],
             "encoded": encode(np.ones(SHAPE, np.uint8))}
    r = user.client.post("/api/relabel_from_affinity", json={
        "mask": encode(cells["b"].astype(np.uint32)), "width": width, "height": height,
        "affinityGraph": graph})
    assert r.status_code == 200
    assert r.json()["affinityGraph"] == graph
