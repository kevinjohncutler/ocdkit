"""Saving the cell labels of a 2D image to a file beside it."""

from __future__ import annotations

import base64
import errno
import gzip
import io
import os
import sys

import imageio.v2 as imageio
import numpy as np
import pytest
import tifffile

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER  # noqa: E402
from ocdkit.viewer.uploads import remove_uploads  # noqa: E402

SHAPE = (40, 60)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path / "state"))
    return TestClient(create_app(), raise_server_exceptions=False)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "images").mkdir()
    return tmp_path / "images"


def _labels(top=7):
    labels = np.zeros(SHAPE, np.uint32)
    labels[:10, :10], labels[20:, 30:] = 3, top
    return labels


def _image(folder, name="a.png"):
    path = folder / name
    imageio.imwrite(path, np.random.default_rng(0).integers(0, 256, SHAPE, np.uint8))
    return path


def _open(path):
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    return state


def _save(client, state, labels, image=None, pack=gzip.compress):
    image = str(state.current_path or "") if image is None else image
    return client.post(f"/api/save_labels/{state.session_id}", params={"image": image},
                       content=pack(labels.astype("<u4").tobytes()))


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif", "a.b.png"])
@pytest.mark.parametrize("pack", [gzip.compress, bytes])
def test_the_file_is_beside_the_image_and_loads_again(client, folder, name, pack):
    path = _image(folder, name)
    answer = _save(client, _open(path), _labels(), pack=pack)
    saved = folder / (path.stem + "_masks_edited.tif")
    assert answer.json() == {"ok": True, "cells": 2, "path": str(saved)}
    assert sorted(p.name for p in folder.iterdir()) == sorted([name, saved.name])
    assert np.array_equal(tifffile.imread(saved), _labels())
    state = _open(path)
    assert np.array_equal(SESSION_MANAGER.sidecar_mask_2d(state), _labels())
    assert SESSION_MANAGER.build_config(state)["hasSidecarMask"]
    assert state.files == [path]


@pytest.mark.parametrize("top, dtype", [(0, np.uint8), (255, np.uint8), (256, np.uint16), (65536, np.uint32)])
def test_the_file_is_small_and_lossless(client, folder, top, dtype):
    state = _open(_image(folder))
    path = _save(client, state, _labels(top)).json()["path"]
    with tifffile.TiffFile(path) as file:
        page = file.pages[0]
        assert page.dtype == dtype and page.shape == SHAPE
        assert page.compression == tifffile.COMPRESSION.ADOBE_DEFLATE   # ImageJ reads it
        assert np.array_equal(page.asarray(), _labels(top))


@pytest.mark.parametrize("mask", ["a_masks.png", "a_masks.tif", "a_cp_masks.png"])
def test_the_original_masks_stay_as_they_are(client, folder, mask):
    path = _image(folder)
    imageio.imwrite(folder / mask, _labels(9).astype(np.uint8))
    before = (folder / mask).read_bytes()
    for top in (5, 6):   # the second time replaces the first
        answer = _save(client, _open(path), _labels(top)).json()
        assert answer["path"] == str(folder / mask.replace("masks", "masks_edited").replace(".png", ".tif"))
        assert np.array_equal(SESSION_MANAGER.sidecar_mask_2d(_open(path)), _labels(top))
    assert (folder / mask).read_bytes() == before
    assert len(list(folder.iterdir())) == 3


def test_the_masks_of_the_sample_are_not_those_of_its_neighbor(client, folder, monkeypatch):
    sample, neighbor = _image(folder), _image(folder, "b.png")
    tifffile.imwrite(folder / "a_masks.tif", _labels())
    monkeypatch.setenv("OCDKIT_VIEWER_SAMPLE_MASKS", str(folder / "a_masks.tif"))
    for image, top in ((sample, 7), (neighbor, 9)):
        assert _save(client, _open(image), _labels(top)).json()["ok"]
    assert np.array_equal(tifffile.imread(folder / "a_masks_edited.tif"), _labels(7))
    assert np.array_equal(tifffile.imread(folder / "b_masks_edited.tif"), _labels(9))


def test_an_edited_mask_of_another_program_still_loads(folder):
    path = _image(folder)
    imageio.imwrite(folder / "a_masks.png", _labels(9).astype(np.uint8))
    imageio.imwrite(folder / "a_masks_edited.png", _labels(5).astype(np.uint8))
    assert np.array_equal(SESSION_MANAGER.sidecar_mask_2d(_open(path)), _labels(5))


def _check_download(answer, name, reason):
    answer = answer.json()
    assert "path" not in answer and answer["cells"] == 2
    assert answer["name"] == name and reason in answer["reason"]
    data = io.BytesIO(base64.b64decode(answer["tiff"]))
    assert tifffile.imread(data).dtype == np.uint8


def _upload(client, session, name="cells.png", shape=SHAPE):
    image = io.BytesIO()
    imageio.imwrite(image, np.zeros(shape, np.uint8), format="png")
    client.post("/api/upload_image", data={"sessionId": session.session_id},
                files={"file": (name, image.getvalue())})
    return str(SESSION_MANAGER.get_or_create(session.session_id).current_path)


def test_an_uploaded_image_has_no_folder(client):
    session = SESSION_MANAGER.get_or_create(None)
    _upload(client, session)
    _check_download(_save(client, session, _labels()), "cells_masks_edited.tif", "no folder")
    assert not list(session.current_path.parent.glob("cells_masks*"))


@pytest.mark.parametrize("gone", ["another tab", "restart"])
def test_an_uploaded_image_that_is_gone_can_still_be_saved(client, folder, gone):
    """The labels are on the page, and the server has kept the size."""
    session = SESSION_MANAGER.get_or_create(None)
    image = _upload(client, session)
    if gone == "restart":
        remove_uploads()
        SESSION_MANAGER._sessions.clear()
        assert not os.path.exists(image)
    else:
        _upload(client, session, "other.png", (8, 8))
    _check_download(_save(client, session, _labels(), image), "cells_masks_edited.tif", "no folder")
    assert _save(client, session, _labels()[:-1], image).status_code == 400
    # only what this browser has sent, and never an image in a folder of the user
    other = SESSION_MANAGER.get_or_create(None)
    assert _save(client, other, _labels(), image).status_code == 409
    first, second = _image(folder), _image(folder, "b.png")
    SESSION_MANAGER.set_image(other, first)
    SESSION_MANAGER.set_image(other, second)
    assert _save(client, other, _labels(), str(first)).status_code == 409
    assert sorted(p.name for p in folder.iterdir()) == ["a.png", "b.png"]


def test_the_sample_has_no_folder(client, monkeypatch):
    monkeypatch.setattr("ocdkit.viewer.session.get_preload_image_path", lambda: None)
    state = SESSION_MANAGER.get_or_create(None)
    labels = np.zeros(state.current_image.shape[:2], np.uint32)
    labels[0, :2] = 1, 2
    _check_download(_save(client, state, labels), "sample_masks_edited.tif", "no folder")


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder that this user cannot write")
def test_a_read_only_folder(client, folder):
    state = _open(_image(folder))
    folder.chmod(0o500)
    try:
        _check_download(_save(client, state, _labels()), "a_masks_edited.tif", "Permission denied")
    finally:
        folder.chmod(0o700)


def test_a_file_that_must_stay_is_not_replaced(client, folder):
    """Both names of the mask belong to stacks, or the mask cannot be read now."""
    state = _open(_image(folder))
    names = [folder / name for name in ("a_masks_edited.tif", "a.png_masks_edited.tif")]
    for path in names:
        tifffile.imwrite(path, np.ones((5, *SHAPE), np.uint8), photometric="minisblack")
    before = [path.read_bytes() for path in names]
    _check_download(_save(client, state, _labels()), names[1].name,
                    f"{names[1].name} already exists and holds the cells of another image.")
    assert [path.read_bytes() for path in names] == before
    names[1].unlink()
    assert _save(client, state, _labels()).json()["path"] == str(names[1])
    names[1].chmod(0)
    if os.access(names[1], os.R_OK):                      # Windows, or running as root
        pytest.skip("a file cannot be made unreadable here")
    _check_download(_save(client, state, _labels(9)), names[1].name,
                    f"{names[1].name} cannot be read (Permission denied).")
    names[1].chmod(0o644)
    assert np.array_equal(tifffile.imread(names[1]), _labels())


def test_a_full_disk_leaves_the_last_file(client, folder, monkeypatch):
    state = _open(_image(folder))
    _save(client, state, _labels(5))

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    answer = _save(client, state, _labels(6))
    assert answer.status_code == 500
    assert "No space left on device" in answer.json()["error"]
    assert np.array_equal(tifffile.imread(folder / "a_masks_edited.tif"), _labels(5))
    assert len(list(folder.iterdir())) == 2


def test_labels_of_another_image_are_refused(client, folder):
    state = _open(_image(folder))
    assert _save(client, state, _labels(), image=str(folder / "b.png")).status_code == 409
    assert _save(client, state, _labels()[:-1]).status_code == 400
    assert _save(client, state, np.zeros((400, 600))).status_code == 400
    assert _save(client, state, np.zeros((400, 600)), pack=bytes).status_code == 400
    assert _save(client, state, _labels(), pack=lambda data: gzip.compress(data)[:20] + b"?" * 40).status_code == 400
    assert [p.name for p in folder.iterdir()] == ["a.png"]
