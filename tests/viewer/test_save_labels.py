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
    saved = folder / (path.stem + "_masks.tif")
    answer = answer.json()
    assert answer.pop("version")
    assert answer == {"ok": True, "cells": 2, "path": str(saved)}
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


def test_the_masks_of_the_sample_are_not_those_of_its_neighbor(client, folder, monkeypatch):
    sample, neighbor = _image(folder), _image(folder, "b.png")
    tifffile.imwrite(folder / "a_masks.tif", _labels())
    monkeypatch.setenv("OCDKIT_VIEWER_SAMPLE_MASKS", str(folder / "a_masks.tif"))
    for image, top in ((sample, 7), (neighbor, 9)):
        assert _save(client, _open(image), _labels(top)).json()["ok"]
    assert np.array_equal(tifffile.imread(folder / "a_masks.tif"), _labels())
    assert np.array_equal(tifffile.imread(folder / "a_masks_edited.tif"), _labels(7))
    assert np.array_equal(tifffile.imread(folder / "b_masks.tif"), _labels(9))


def test_an_edited_mask_of_another_program_still_loads(folder):
    path = _image(folder)
    imageio.imwrite(folder / "a_masks.png", _labels(9).astype(np.uint8))
    imageio.imwrite(folder / "a_masks_edited.png", _labels(5).astype(np.uint8))
    assert np.array_equal(SESSION_MANAGER.sidecar_mask_2d(_open(path)), _labels(5))


def _check_download(answer, name, reason):
    answer = answer.json()
    assert "path" not in answer and answer["cells"] == 2
    assert answer["name"] == name and reason in answer["reason"]
    labels = tifffile.imread(io.BytesIO(base64.b64decode(answer["tiff"])))
    assert labels.dtype == np.uint8 and np.unique(labels).size == 3
    return labels


def _upload(client, session, name="cells.png", shape=SHAPE):
    image = io.BytesIO()
    imageio.imwrite(image, np.zeros(shape, np.uint8), format="png")
    client.post("/api/upload_image", data={"sessionId": session.session_id},
                files={"file": (name, image.getvalue())})
    return str(SESSION_MANAGER.get_or_create(session.session_id).current_path)


def test_an_uploaded_image_has_no_folder(client):
    session = SESSION_MANAGER.get_or_create(None)
    _upload(client, session, "zürich 1.png")
    for _ in range(2):
        labels = _check_download(_save(client, session, _labels()), "zürich 1_masks.tif", "no folder")
        assert np.array_equal(labels, _labels())
    assert not list(session.current_path.parent.glob("*_masks*"))   # not picked up by another upload of that name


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
    _check_download(_save(client, session, _labels(), image), "cells_masks.tif", "no folder")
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
    _check_download(_save(client, state, labels), "sample_masks.tif", "no folder")


@pytest.mark.skipif(sys.platform == "win32" or not hasattr(os, "geteuid") or os.geteuid() == 0,
                    reason="needs a folder that this user cannot write")
def test_a_read_only_folder(client, folder):
    state = _open(_image(folder))
    folder.chmod(0o500)
    try:
        _check_download(_save(client, state, _labels()), "a_masks.tif", "Permission denied")
        folder.chmod(0o700)
        imageio.imwrite(folder / "a_masks.png", _labels(9).astype(np.uint8))
        folder.chmod(0o500)
        _check_download(_save(client, state, _labels()), "a_masks_edited.tif", "Permission denied")
    finally:
        folder.chmod(0o700)


def test_a_file_that_must_stay_is_not_replaced(client, folder):
    """All names of the mask belong to stacks, or the mask cannot be read now."""
    state = _open(_image(folder))
    names = [folder / name for name in ("a_masks.tif", "a_masks_edited.tif", "a.png_masks_edited.tif")]
    for path in names:
        tifffile.imwrite(path, np.ones((5, *SHAPE), np.uint8), photometric="minisblack")
    before = [path.read_bytes() for path in names]
    last = names[-1]
    _check_download(_save(client, state, _labels()), last.name,
                    f"{last.name} already exists and holds the cells of another image.")
    assert [path.read_bytes() for path in names] == before
    last.unlink()
    assert _save(client, state, _labels()).json()["path"] == str(last)
    last.chmod(0)
    if os.access(last, os.R_OK):                          # Windows, or running as root
        pytest.skip("a file cannot be made unreadable here")
    _check_download(_save(client, state, _labels(9)), last.name,
                    f"{last.name} cannot be read (Permission denied).")
    last.chmod(0o644)
    assert np.array_equal(tifffile.imread(last), _labels())


def test_a_full_disk_leaves_the_last_file(client, folder, monkeypatch):
    state = _open(_image(folder))
    _save(client, state, _labels(5))

    def full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", full)
        answer = _save(client, state, _labels(6))
    assert answer.status_code == 500
    assert "No space left on device" in answer.json()["error"]
    assert np.array_equal(tifffile.imread(folder / "a_masks.tif"), _labels(5))
    assert _save(client, state, _labels(6)).json()["path"] == str(folder / "a_masks.tif")   # there is space again
    assert len(list(folder.iterdir())) == 2


def test_labels_of_another_image_are_refused(client, folder):
    state = _open(_image(folder))

    def refused(status, labels=_labels(), **options):
        answer = _save(client, state, labels, **options)
        assert answer.status_code == status and (answer.json().get("detail") or answer.json()["error"])

    def all_refused():
        refused(409, image=str(folder / "b.png"))
        refused(400, _labels()[:-1])
        refused(400, np.zeros((400, 600)))
        refused(400, np.zeros((400, 600)), pack=bytes)
        refused(400, pack=lambda data: data[:-4])
        refused(400, pack=lambda data: gzip.compress(data)[:20] + b"?" * 40)

    all_refused()
    assert [p.name for p in folder.iterdir()] == ["a.png"]
    assert _save(client, state, _labels()).json()["path"] == str(folder / "a_masks.tif")
    all_refused()
    assert np.array_equal(tifffile.imread(folder / "a_masks.tif"), _labels())
