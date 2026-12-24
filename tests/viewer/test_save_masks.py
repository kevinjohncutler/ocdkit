"""Saving masks to a file next to the image, never over a file that was already there."""

from __future__ import annotations

import io

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from skimage import io as skio

from ocdkit.viewer.app import create_app
from ocdkit.viewer.session import SESSION_MANAGER, SessionManager


def _labels(shape=(16, 20)):
    m = np.zeros(shape, np.uint32)
    m[..., 2:6, 2:6] = 1
    m[..., 8:12, 3:9] = 300
    return m


def _open(path, shape=(16, 20)):
    data = (np.arange(np.prod(shape)) % 251).astype(np.uint8).reshape(shape)
    skio.imsave(path, data, check_contrast=False) if path.suffix == ".png" else tifffile.imwrite(path, data)
    mgr = SessionManager()
    state = mgr.get_or_create(None)
    mgr.set_image(state, path)
    return mgr, state


@pytest.mark.parametrize("ext", [".tif", ".png"])
def test_first_save_makes_a_masks_file_and_later_saves_replace_it(tmp_path, ext):
    mgr, state = _open(tmp_path / f"a{ext}")
    labels = _labels()
    assert mgr.save_masks(state, labels) == tmp_path / "a_masks.tif"
    labels[2:6, 2:6] = 0
    assert mgr.save_masks(state, labels) == tmp_path / "a_masks.tif"
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), labels)
    assert np.array_equal(mgr.sidecar_mask_2d(state), labels)            # found again when the image is opened
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"a{ext}", "a_masks.tif"]


@pytest.mark.parametrize("existing", ["a_masks.tif", "a_cp_masks.png"])
def test_a_mask_file_that_was_there_is_kept(tmp_path, existing):
    old = _labels().astype(np.uint16)
    path = tmp_path / ("a" + existing[-4:])
    if existing.endswith(".png"):
        skio.imsave(tmp_path / existing, old, check_contrast=False)
    else:
        tifffile.imwrite(tmp_path / existing, old)
    before = (tmp_path / existing).read_bytes()
    mgr, state = _open(path)
    new = _labels() * 2
    saved = mgr.save_masks(state, new)
    assert saved.name == existing[:-4] + "_edited.tif"
    assert (tmp_path / existing).read_bytes() == before
    assert np.array_equal(mgr.sidecar_mask_2d(state), new)               # the edited masks load from now on


def test_a_mask_file_of_another_shape_is_kept(tmp_path):
    tifffile.imwrite(tmp_path / "a_masks.tif", np.ones((4, 4), np.uint8))
    mgr, state = _open(tmp_path / "a.tif")
    assert mgr.save_masks(state, _labels()).name == "a_masks_edited.tif"
    assert tifffile.imread(tmp_path / "a_masks.tif").shape == (4, 4)


def test_volume_masks_that_came_from_no_file(tmp_path):
    shape = (6, 16, 20)
    mgr, state = _open(tmp_path / "v.tif", shape)
    assert state.current_volume is not None
    with pytest.raises(ValueError, match="no masks"):
        mgr.save_masks(state)
    state.current_mask_volume = _labels(shape)
    for _ in range(2):
        assert mgr.save_masks(state).name == "v_masks.tif"
    assert np.array_equal(tifffile.imread(tmp_path / "v_masks.tif"), _labels(shape))


def test_masks_of_an_uploaded_image_are_a_download(tmp_path):
    image = tmp_path / "zürich 1.tif"
    tifffile.imwrite(image, np.zeros((16, 20), np.uint8))
    state, client, labels = SESSION_MANAGER.get_or_create(None), TestClient(create_app()), _labels()
    assert client.get(f"/api/saved_mask/{state.session_id}").status_code == 404
    up = client.post("/api/upload_image", data={"sessionId": state.session_id}, files={"file": (image.name, image.read_bytes())})
    assert up.status_code == 200
    out = client.post(f"/api/save_mask/{state.session_id}", params={"width": 20, "height": 16}, content=labels.astype("<u4").tobytes()).json()
    assert out["name"] == "zürich 1_masks.tif" and out["path"] is None
    got = client.get(out["download"])
    assert "attachment" in got.headers["content-disposition"]
    assert np.array_equal(tifffile.imread(io.BytesIO(got.content)), labels)
    assert not list(state.current_path.parent.glob("*_masks.tif"))        # not picked up by another upload of that name


def test_route(tmp_path):
    tifffile.imwrite(tmp_path / "a.tif", np.zeros((16, 20), np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, tmp_path / "a.tif")
    client, labels = TestClient(create_app()), _labels()
    url = f"/api/save_mask/{state.session_id}"
    ask = {"width": 20, "height": 16, "path": str(tmp_path / "a.tif")}
    ok = client.post(url, params=ask, content=labels.astype("<u4").tobytes())
    assert ok.status_code == 200 and ok.json()["path"] == str(tmp_path / "a_masks.tif")
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), labels)
    wrong_image = client.post(url, params={**ask, "path": str(tmp_path / "b.tif")}, content=labels.tobytes())
    wrong_shape = client.post(url, params={**ask, "width": 10, "height": 32}, content=labels.tobytes())
    cut_off = client.post(url, params=ask, content=labels.tobytes()[:-4])
    for bad in (wrong_image, wrong_shape, cut_off):
        assert bad.status_code == 400 and bad.json()["detail"]
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), labels)
