"""Requests about the labels of a stack with values that make no sense: the answer says so,
and neither the labels nor their undo history change."""

import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
tifffile = pytest.importorskip("tifffile")

from fastapi.testclient import TestClient

from ocdkit.viewer.app import create_app
from ocdkit.viewer.session import SESSION_MANAGER

SHAPE = (6, 20, 30)
RAY = {"ro": [0, 0, -5], "rd": [0, 0, 1], "boxMin": [-1, -1, -1], "boxMax": [1, 1, 1]}
STROKE, HUGE = b"\1" * 600, 10**30
XYZ, NO_LABEL, NO_JSON, TOO_LARGE = "numbers for x, y, and z", "Labels go up to", "JSON object", "too large"


@pytest.fixture
def stack(tmp_path):
    """A stack with one cell, a client, and a function that posts to its session."""
    tifffile.imwrite(tmp_path / "vol.tif", np.zeros(SHAPE, np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, tmp_path / "vol.tif")
    client = TestClient(create_app(), raise_server_exceptions=False)

    def post(route, query="", content=b"", dtype="uint8"):
        content = content if isinstance(content, bytes) else json.dumps(content).encode()
        return client.post(f"/api/{route}/{state.session_id}?{query}", content=content,
                           headers={"X-Mask-Dtype": dtype})

    footprint = np.zeros(SHAPE[1:], np.uint8)
    footprint[4:9, 4:9] = 1
    assert post("paint_sphere", "z=2", footprint.tobytes()).json()["ok"]
    return state, client, post


@pytest.mark.parametrize("route, query, content, dtype, reason", [
    ("paint_balls", "", b"{", "", NO_JSON),
    ("paint_balls", "", b"\xff", "", NO_JSON),
    ("paint_balls", "", [1, 2, 3], "", NO_JSON),
    ("paint_balls", "", {}, "", XYZ),
    ("paint_balls", "", {"centers": []}, "", XYZ),
    ("paint_balls", "", {"centers": [[1, 2]]}, "", XYZ),
    ("paint_balls", "", {"centers": [{"x": 1}]}, "", XYZ),
    ("paint_balls", "", {"centers": [[1, 2, None]]}, "", XYZ),
    ("paint_balls", "", {"centers": [[1, 2, 3], [float("inf"), 2, 3]]}, "", XYZ),
    ("paint_balls", "", {"centers": [[1, 2, 3], [1e6, 2, 3]]}, "", "far outside"),
    ("paint_balls", "radius=inf", {"centers": [[1, 2, 3]]}, "", "far outside"),
    ("paint_balls", f"label={HUGE}", {"centers": [[6, 6, 2]]}, "", NO_LABEL),
    ("paint_balls", f"group={HUGE}", {"centers": [[6, 6, 2]]}, "", NO_LABEL),
    ("paint_sphere", "", b"123", "", "20 pixels"),
    ("paint_sphere", "axis=1", STROKE, "", "30 x 6 pixels"),
    ("paint_sphere", f"z={HUGE}", STROKE, "", TOO_LARGE),
    ("paint_sphere", f"z=2&label={HUGE}", STROKE, "", NO_LABEL),
    ("paint_sphere", f"z=2&group={HUGE}", STROKE, "", NO_LABEL),
    ("mask_slice", "z=2", b"123", "uint8", "3 bytes"),
    ("mask_slice", "z=2", STROKE * 8, "text", "text is no type"),
    ("mask_slice", "z=2", STROKE * 8, "S8", "S8 is no type"),
    ("mask_slice", "z=2", np.full(600, np.inf).tobytes(), "float64", TOO_LARGE),
    ("mask_slice", "z=2", np.full(600, 2**32 + 1).tobytes(), "int64", NO_LABEL),
    ("fill_ray", "group=2", b"", "", NO_JSON),
    ("fill_ray", "group=2", {}, "", "ro must hold " + XYZ),
    ("fill_ray", "group=2", RAY | {"rd": "abc"}, "", "rd must hold " + XYZ),
    ("fill_ray", "group=2", RAY | {"boxMin": [float("nan")] * 3}, "", "boxMin must hold " + XYZ),
    ("pick_ray", "", b"", "", NO_JSON),
    ("pick_ray", "", RAY | {"boxMax": [1]}, "", "boxMax must hold " + XYZ),
    ("fill_cell", f"z=2&y=5&x=5&target={HUGE}", b"", "", NO_LABEL),
    ("fill_cell", f"z=2&y=5&x=5&group={HUGE}", b"", "", NO_LABEL),
    ("fill_label", f"label=1&target={HUGE}", b"", "", NO_LABEL),
])
def test_values_without_sense_are_refused_with_the_reason(stack, route, query, content, dtype, reason):
    state, _, post = stack
    before, groups = state.current_mask_volume.copy(), dict(state.label_group)
    answer = post(route, query, content, dtype)
    assert answer.status_code == 400, answer.text
    assert reason in answer.json()["detail"]
    assert np.array_equal(state.current_mask_volume, before) and state.label_group == groups
    assert post("undo").json()["changed"] and not state.current_mask_volume.any()
    assert post("redo").json()["changed"] and np.array_equal(state.current_mask_volume, before)


def test_places_outside_the_stack_hold_no_cell(stack):
    state, client, post = stack
    for z, y, x in ((99, 5, 5), (-1, 5, 5), (2, 99, 5), (2, 5, -1), (HUGE, 5, 5)):
        where = f"z={z}&y={y}&x={x}"
        assert client.get(f"/api/label_at/{state.session_id}?{where}").json() == {"label": 0, "group": 0}
        assert post("fill_cell", where + "&erase=1").json()["label"] == 0
    for axis, where in ((0, "z=2&y=5&x=6"), (1, "z=5&y=2&x=6"), (2, "z=6&y=2&x=5")):
        assert client.get(f"/api/label_at/{state.session_id}?axis={axis}&{where}").json()["label"] == 1
    assert post("pick_ray", content=RAY | {"boxMax": RAY["boxMin"]}).json()["label"] == 0
    assert state.current_mask_volume.any()
