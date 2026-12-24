"""Debounced autosave of the edited mask to disk.

Edits never touch the uploaded original — they go to a ``*_edited`` sibling — and
reopening the volume resumes from that edited file. This is what makes work
durable across page refresh / server restart / disconnect (the file is on disk).
"""
import base64
import errno
import io
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("imageio")
pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")
from imageio import v2 as imageio

from ocdkit.viewer.session import SESSION_MANAGER, SessionManager


def _volume(folder, name="vol", masks=True, shape=(8, 30, 30)):
    """A volume and (unless told not to) its *_masks.tif sidecar; returns the image path."""
    img = folder / f"{name}.tif"
    tifffile.imwrite(str(img), (np.random.default_rng(0).random(shape) * 255).astype(np.uint8))
    if masks:
        m = np.zeros(shape, np.uint8)
        m[:, 4:10, 4:26] = 1
        tifffile.imwrite(str(folder / f"{name}_masks.tif"), m)
    return img


def _open(img, manager=SESSION_MANAGER):
    state = manager.get_or_create(None)
    manager.set_image(state, img)                    # auto-attaches its *_masks.tif
    return state


def _setup(tmp_path):
    """Volume + an original *_masks.tif sidecar; returns (state, image_path, masks_path)."""
    img = _volume(tmp_path)
    return _open(img), img, tmp_path / "vol_masks.tif"


def _disk(shape2d, cy, cx, r):
    yy, xx = np.mgrid[0:shape2d[0], 0:shape2d[1]]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r


def _paint(state, label=5, z=4, manager=SESSION_MANAGER):
    """One stroke of cell *label* on the empty part of slice *z*."""
    manager.paint_sphere(state, z, 0, 0, 0, _disk((30, 30), 22, 15, 4), label=label)


def _painted(labels, label=5, z=4):
    return int(np.asarray(labels)[z, 22, 15]) == label


def _saved(path, label=5, z=4):
    """True when the file at *path* holds the stroke of :func:`_paint`."""
    return path.exists() and _painted(imageio.imread(path), label, z)


def _sent(answer, name, reason, cells=2):
    """The labels in the file that the Save button gets where there is no folder for it."""
    assert answer["ok"] and "path" not in answer and answer["cells"] == cells
    assert answer["name"] == name and reason in answer["reason"]
    return tifffile.imread(io.BytesIO(base64.b64decode(answer["tiff"])))


def _press_save(state):
    """The answer to the Save button on the volume of *state*."""
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    r = TestClient(create_app(), raise_server_exceptions=False).post(f"/api/save_mask/{state.session_id}")
    assert r.status_code == 200, r.text
    return r.json()


def test_edited_path_suffix_and_no_double_suffix(tmp_path):
    p = tmp_path / "foo_masks.tif"
    assert SESSION_MANAGER._edited_mask_path(p).name == "foo_masks_edited.tif"
    # an already-edited file maps to itself (no foo_masks_edited_edited.tif)
    e = tmp_path / "foo_masks_edited.tif"
    assert SESSION_MANAGER._edited_mask_path(e) == e


def test_autosave_writes_edited_and_leaves_original_untouched(tmp_path):
    state, img, masks = _setup(tmp_path)
    original_before = np.asarray(imageio.imread(masks)).copy()
    SESSION_MANAGER.paint_sphere(state, 4, 0, 2, 0, _disk((30, 30), 22, 15, 4))
    dest = SESSION_MANAGER.save_edited_mask(state)
    edited = masks.with_name("vol_masks_edited.tif")
    assert dest == str(edited) and edited.exists()
    # the ORIGINAL upload is byte-for-byte unchanged
    assert np.array_equal(np.asarray(imageio.imread(masks)), original_before)
    # the EDITED file reflects the edit (a new region appeared)
    saved = np.asarray(imageio.imread(edited))
    assert int(saved[4, 22, 15]) != 0
    assert not edited.with_name(edited.name + ".tmp").exists()   # atomic: no temp left behind


def test_debounce_timer_fires_without_manual_save(tmp_path, monkeypatch):
    state, img, masks = _setup(tmp_path)
    monkeypatch.setattr(SESSION_MANAGER, "SAVE_DEBOUNCE_SECONDS", 0.15)
    edited = masks.with_name("vol_masks_edited.tif")
    assert not edited.exists()
    SESSION_MANAGER.paint_sphere(state, 4, 0, 3, 0, _disk((30, 30), 22, 15, 4))  # arms the timer
    deadline = time.time() + 3.0
    while not edited.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert edited.exists(), "debounced autosave timer did not write the edited mask"


def test_debounce_coalesces_rapid_edits(tmp_path, monkeypatch):
    """Many quick strokes arm-and-reset one timer → a single write of the final state."""
    state, img, masks = _setup(tmp_path)
    monkeypatch.setattr(SESSION_MANAGER, "SAVE_DEBOUNCE_SECONDS", 0.3)
    edited = masks.with_name("vol_masks_edited.tif")
    for cx in range(12, 24, 2):
        SESSION_MANAGER.paint_sphere(state, 4, 0, 2, 0, _disk((30, 30), 22, cx, 3))
        time.sleep(0.05)                                  # faster than the debounce → coalesce
    assert not edited.exists()                            # not written yet (timer kept resetting)
    deadline = time.monotonic() + 10                      # the debounce, then the write (slow CI runners)
    while not edited.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert edited.exists()
    saved = np.asarray(imageio.imread(edited))
    assert int(saved[4, 22, 22]) != 0                     # the LAST stroke is present


def test_reopen_resumes_from_edited_file(tmp_path):
    state, img, masks = _setup(tmp_path)
    SESSION_MANAGER.paint_sphere(state, 5, 0, 2, 0, _disk((30, 30), 22, 15, 4))
    SESSION_MANAGER.save_edited_mask(state)
    edited_voxel = int(state.current_mask_volume[5, 22, 15])
    assert edited_voxel != 0

    # a brand-new session reopening the SAME image must pick up the edited mask
    state2 = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state2, img)
    assert int(state2.current_mask_volume[5, 22, 15]) == edited_voxel   # resumed ✓
    # and it keeps saving to the SAME edited file (source stays the original)
    assert state2.mask_source_path == masks.resolve()
    assert SESSION_MANAGER._edited_mask_path(state2.mask_source_path).name == "vol_masks_edited.tif"


# ----- an edit is never lost: every way to leave a volume writes it first -----


def test_edit_right_before_switching_images_is_saved(tmp_path, monkeypatch):
    """The edit lands in the file of the volume it was made on. The volume opened
    next was never edited, so the timer that was still running makes no file for it."""
    monkeypatch.setattr(SESSION_MANAGER, "SAVE_DEBOUNCE_SECONDS", 0.2)
    a, b = _volume(tmp_path, "a"), _volume(tmp_path, "b")
    state = _open(a)
    _paint(state)
    SESSION_MANAGER.set_image(state, b)
    assert _saved(tmp_path / "a_masks_edited.tif")
    time.sleep(0.6)
    assert not (tmp_path / "b_masks_edited.tif").exists()
    SESSION_MANAGER.set_image(state, a)
    assert _painted(state.current_mask_volume)


def test_edit_right_before_loading_another_mask_is_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(SESSION_MANAGER, "SAVE_DEBOUNCE_SECONDS", 0.2)
    state, img, masks = _setup(tmp_path)
    other = tmp_path / "other.tif"
    other.write_bytes(masks.read_bytes())
    _paint(state)
    SESSION_MANAGER.set_mask(state, other)
    assert _saved(tmp_path / "vol_masks_edited.tif")
    time.sleep(0.6)
    assert not (tmp_path / "other_edited.tif").exists()
    # the "load masks" button goes back to the edited file, with an edit in it that is one moment old
    SESSION_MANAGER.set_mask(state, tmp_path / "vol_masks_edited.tif")
    _paint(state, label=6, z=2)
    assert SESSION_MANAGER.try_auto_mask(state) == str(tmp_path / "vol_masks_edited.tif")
    assert _painted(state.current_mask_volume) and _painted(state.current_mask_volume, 6, 2)


def test_edit_of_an_evicted_session_is_saved(tmp_path):
    manager = SessionManager(max_count=1, ttl_seconds=0)
    state = _open(_volume(tmp_path), manager)
    _paint(state, manager=manager)
    manager.get_or_create(None)                           # the cap drops the first session
    assert manager.session_count() == 1
    assert _saved(tmp_path / "vol_masks_edited.tif")


def test_edit_right_before_shutdown_is_saved(tmp_path):
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    img = _volume(tmp_path)
    with TestClient(create_app()) as client:
        client.get("/")
        sid = client.cookies.get("OCDSESSION")
        assert client.post("/api/open_image", json={"sessionId": sid, "path": str(img)}).status_code == 200
        r = client.post(f"/api/paint_sphere/{sid}?z=4&label=5",
                        content=_disk((30, 30), 22, 15, 4).astype(np.uint8).tobytes())
        assert r.json()["ok"] and r.json()["saveError"] is None
    assert _saved(tmp_path / "vol_masks_edited.tif")


_SERVER = """
import sys, uvicorn
from ocdkit.viewer.plugins.registry import REGISTRY
REGISTRY.discover = lambda *args, **kwargs: None      # only the bundled plugin
from ocdkit.viewer.app import create_app
uvicorn.run(create_app(), port=int(sys.argv[1]), log_level="warning")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a child process cannot be sent Ctrl+C there")
@pytest.mark.parametrize("name, presses", [("SIGINT", 1), ("SIGINT", 2), ("SIGTERM", 1), ("SIGHUP", 1)])
def test_edit_right_before_the_server_is_stopped_is_saved(tmp_path, name, presses):
    """A real server, stopped right after a stroke: with Ctrl+C, by another program, or by
    closing its terminal window. While a request is still open the first Ctrl+C waits for
    it and the second one quits at once, which must not lose the stroke either."""
    img = _volume(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, OCDKIT_VIEWER_SAMPLE_IMAGE=str(img), OCDKIT_VIEWER_AUTOSAVE_DEBOUNCE="60",
               OCDKIT_VIEWER_SESSION_STORE=str(tmp_path / "sessions.json"))
    server = subprocess.Popen([sys.executable, "-c", _SERVER, str(port)], env=env)
    hanging = None
    try:
        deadline = time.monotonic() + 90
        while True:
            try:
                page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=60)
                break
            except OSError:
                assert server.poll() is None and time.monotonic() < deadline, "the server did not start"
                time.sleep(0.2)
        sid = page.headers["Set-Cookie"].split("OCDSESSION=")[1].split(";")[0]
        urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{port}/api/paint_sphere/{sid}?z=4&label=5", method="POST",
            data=_disk((30, 30), 22, 15, 4).astype(np.uint8).tobytes()), timeout=60).read()
        if presses == 2:                                  # a request whose body never arrives
            hanging = socket.create_connection(("127.0.0.1", port), timeout=10)
            hanging.sendall(f"POST /api/paint_sphere/{sid} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                            "Content-Length: 900\r\n\r\n".encode())
            time.sleep(0.5)
        server.send_signal(getattr(signal, name))
        if presses == 2:
            time.sleep(1.0)
            assert server.poll() is None                  # still waiting for that request
            server.send_signal(signal.SIGINT)
        server.wait(timeout=30)
    finally:
        if hanging is not None:
            hanging.close()
        if server.poll() is None:
            server.kill()
            server.wait(timeout=10)
    assert _saved(tmp_path / "vol_masks_edited.tif")


def test_edit_during_a_save_is_saved_after_it(tmp_path, monkeypatch):
    """A stroke does not wait for a write that is running. The next save does, so the
    older copy of the labels is never the one that stays in the file."""
    state, img, masks = _setup(tmp_path)
    write, started, go_on = SESSION_MANAGER._write_mask_atomic, threading.Event(), threading.Event()

    def slow_once(*args, **kwargs):
        if not started.is_set():
            started.set()
            assert go_on.wait(20)
        return write(*args, **kwargs)

    monkeypatch.setattr(SESSION_MANAGER, "_write_mask_atomic", slow_once)
    saves = [threading.Thread(target=SESSION_MANAGER.flush_autosave, args=(state,)) for _ in range(2)]
    _paint(state)
    saves[0].start()
    assert started.wait(20)
    _paint(state, label=6, z=2)                           # returns although the write is not done
    saves[1].start()
    time.sleep(0.2)
    go_on.set()
    for t in saves:
        t.join(20)
    edited = tmp_path / "vol_masks_edited.tif"
    assert _saved(edited) and _saved(edited, 6, 2) and not state.mask_unsaved


def test_edits_of_a_linked_mask_are_found_again(tmp_path):
    """The mask beside the volume is a link to a file in another folder: its edits go
    beside the link, which is where the volume looks for them when it is reopened."""
    img = _volume(tmp_path)
    (tmp_path / "store").mkdir()
    link, stored = tmp_path / "vol_masks.tif", tmp_path / "store" / "labels.tif"
    link.rename(stored)
    try:
        link.symlink_to(stored)
    except OSError:
        pytest.skip("links cannot be made here")
    state = _open(img)
    _paint(state)
    assert SESSION_MANAGER.save_edited_mask(state) == str(tmp_path / "vol_masks_edited.tif")
    assert _painted(_open(img).current_mask_volume)


# ----- a save that fails says so ------------------------------------------


@pytest.fixture
def locked_folder(tmp_path):
    """A volume in a folder that cannot be written, and a function that unlocks it."""
    folder = tmp_path / "locked"
    folder.mkdir()
    _volume(folder)
    folder.chmod(0o555)
    if os.access(folder, os.W_OK):                        # Windows, or running as root
        folder.chmod(0o755)
        pytest.skip("a folder cannot be made read-only here")
    yield folder
    folder.chmod(0o755)
    SESSION_MANAGER.flush_all()


def test_failed_save_is_reported_and_tried_again(locked_folder):
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    state = _open(locked_folder / "vol.tif")
    sid, edited = state.session_id, locked_folder / "vol_masks_edited.tif"
    client = TestClient(create_app())
    stroke = _disk((30, 30), 22, 15, 4).astype(np.uint8).tobytes()
    assert client.post(f"/api/paint_sphere/{sid}?z=4&label=5", content=stroke).json()["saveError"] is None

    r = client.post(f"/api/save_mask/{sid}?pending=1")
    assert r.status_code == 500 and r.json()["ok"] is False
    assert r.json()["error"] == "save_failed" and "vol_masks_edited.tif" in r.json()["detail"]
    # the Save button sends the file instead, and the edit still waits to be written
    r = client.post(f"/api/save_mask/{sid}")
    labels = _sent(r.json(), "vol_masks_edited.tif", "Permission denied")
    assert np.array_equal(labels, state.current_mask_volume)
    assert [p.name for p in sorted(locked_folder.iterdir())] == ["vol.tif", "vol_masks.tif"]
    # the edit routes repeat it for as long as it lasts
    for route in (f"paint_sphere/{sid}?z=3&label=5", f"mask_slice/{sid}?z=2", f"undo/{sid}", f"redo/{sid}"):
        reply = client.post(f"/api/{route}", content=stroke, headers={"X-Mask-Dtype": "uint8"}).json()
        assert "vol_masks_edited.tif" in reply["saveError"] and reply["canUndo"]
    assert SESSION_MANAGER.flush_autosave(state) is False

    locked_folder.chmod(0o755)
    r = client.post(f"/api/save_mask/{sid}")
    assert r.status_code == 200 and r.json() == {"ok": True, "cells": 2, "path": str(edited)}
    assert _saved(edited)
    assert client.post(f"/api/undo/{sid}").json()["saveError"] is None


def test_edit_that_cannot_be_saved_comes_back_with_its_volume(locked_folder, tmp_path):
    """Leaving a volume whose folder cannot be written still works, and its edit is
    there on return, in any session, until it can be written."""
    state = _open(locked_folder / "vol.tif")
    _paint(state)
    SESSION_MANAGER.set_image(state, _volume(tmp_path, "elsewhere"))
    assert int(state.current_mask_volume.max()) == 1 and "vol_masks_edited.tif" in state.save_error
    state = _open(locked_folder / "vol.tif")
    assert _painted(state.current_mask_volume)
    locked_folder.chmod(0o755)
    assert SESSION_MANAGER.flush_autosave(state)
    assert _saved(locked_folder / "vol_masks_edited.tif")


def test_a_download_is_named_as_an_edit_only_of_a_file(locked_folder):
    """Labels drawn on a volume without a mask file are no edited version of anything."""
    locked_folder.chmod(0o755)
    state = _open(_volume(locked_folder, "bare", masks=False))
    locked_folder.chmod(0o555)
    _paint(state)
    _sent(_press_save(state), "bare_masks.tif", "Permission denied", cells=1)
    locked_folder.chmod(0o755)
    assert _press_save(state)["path"] == str(locked_folder / "bare_masks_edited.tif")
    locked_folder.chmod(0o555)
    _sent(_press_save(state), "bare_masks_edited.tif", "Permission denied", cells=1)


@pytest.mark.parametrize("button", ["open_mask", "auto_mask"])
def test_edits_are_not_in_their_own_way_when_no_other_mask_was_opened(locked_folder, tmp_path, button):
    """The labels stay open, so they are saved as soon as their folder can be written."""
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    state = _open(_volume(tmp_path, "bare", masks=False))
    SESSION_MANAGER.set_mask(state, locked_folder / "vol_masks.tif")
    _paint(state)
    assert not SESSION_MANAGER.flush_autosave(state)
    # a mask of another shape, and a volume that has no mask of its own
    tifffile.imwrite(tmp_path / "wrong.tif", np.ones((3, 9, 9), np.uint8), photometric="minisblack")
    r = TestClient(create_app()).post(f"/api/{button}", json={
        "sessionId": state.session_id, "path": str(tmp_path / "wrong.tif")})
    assert r.status_code == 400 if button == "open_mask" else r.json() == {"loaded": False, "path": None}
    assert state.mask_unsaved and _painted(state.current_mask_volume)
    locked_folder.chmod(0o755)
    _paint(state, label=6, z=2)
    assert SESSION_MANAGER.flush_autosave(state), state.save_error
    edited = locked_folder / "vol_masks_edited.tif"
    assert _saved(edited) and _saved(edited, 6, 2) and state.save_error is None


def test_save_of_an_uploaded_volume_sends_the_file(tmp_path, monkeypatch):
    """The folder of an upload goes away with the server, so a file in it is not saved."""
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    monkeypatch.setenv("OCDKIT_VIEWER_UPLOAD_DIR", str(tmp_path / "uploads"))
    (tmp_path / "uploads").mkdir()
    client, sid = TestClient(create_app()), SESSION_MANAGER.get_or_create(None).session_id
    config = client.post("/api/upload_image", data={"sessionId": sid}, files={
        "file": ("scan.tif", _volume(tmp_path, masks=False).read_bytes())}).json()["config"]
    state = SESSION_MANAGER.get(sid)
    _paint(state)
    _paint(state, label=6, z=2)
    labels = _sent(client.post(f"/api/save_mask/{sid}").json(), "scan_masks.tif", "no folder")
    assert np.array_equal(labels, state.current_mask_volume) and labels.dtype == np.uint8
    client.post("/api/open_image", json={"sessionId": sid, "path": config["imagePath"]})
    assert _painted(state.current_mask_volume)           # it is there until the server stops
    # a mask that was opened from a folder is saved in that folder
    masks = tmp_path / "vol_masks.tif"
    tifffile.imwrite(masks, labels)
    SESSION_MANAGER.set_mask(state, masks)
    assert client.post(f"/api/save_mask/{sid}").json()["path"] == str(tmp_path / "vol_masks_edited.tif")


@pytest.mark.parametrize("query", ["", "&pending=1"])
def test_save_refuses_another_volume_than_the_one_on_the_page(tmp_path, query):
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    shown, other = _volume(tmp_path, "shown"), _volume(tmp_path, "other")
    state, client = _open(other), TestClient(create_app())
    _paint(state)
    r = client.post(f"/api/save_mask/{state.session_id}?image={shown}{query}")
    assert r.status_code == 409 and "another image was opened" in r.json()["detail"]
    assert not list(tmp_path.glob("*_edited.tif")) and state.mask_unsaved
    r = client.post(f"/api/save_mask/{state.session_id}?image={other}{query}")
    assert r.json()["ok"] and _saved(tmp_path / "other_masks_edited.tif")


def test_saving_without_a_mask_is_an_error(tmp_path):
    from fastapi.testclient import TestClient
    from ocdkit.viewer.app import create_app

    state = _open(_volume(tmp_path, masks=False))
    r = TestClient(create_app()).post(f"/api/save_mask/{state.session_id}")
    assert r.status_code == 404 and r.json()["error"] == "no_mask"


def test_saves_of_one_file_at_the_same_time_never_mix(tmp_path):
    dest = tmp_path / "vol_masks_edited.tif"
    masks = [np.full((16, 64, 64), 1, np.uint16), np.full((16, 64, 64), 2, np.uint32)]
    for _ in range(50):
        both = [threading.Thread(target=SESSION_MANAGER._write_mask_atomic, args=(dest, m)) for m in masks]
        for t in both:
            t.start()
        for t in both:
            t.join(20)
        assert len(np.unique(tifffile.imread(dest))) == 1
    assert [p.name for p in tmp_path.iterdir()] == [dest.name]      # no temporary file left behind


# ----- a mask drawn from scratch, on a volume that has no mask file --------


def test_mask_drawn_from_scratch_is_saved_beside_the_volume(tmp_path):
    img = _volume(tmp_path, masks=False)
    edited = tmp_path / "vol_masks_edited.tif"
    state = _open(img)
    assert state.mask_source_path is None
    assert SESSION_MANAGER.save_edited_mask(state) is None          # nothing drawn yet
    _paint(state)
    assert SESSION_MANAGER.flush_autosave(state) and _saved(edited)
    _paint(state, label=6, z=2)                                     # and it goes on in the same file
    assert SESSION_MANAGER.save_edited_mask(state) == str(edited)
    reopened = _open(img)
    assert np.array_equal(reopened.current_mask_volume, state.current_mask_volume)
    assert _painted(reopened.current_mask_volume, 6, 2)


def test_stroke_from_scratch_that_was_undone_leaves_no_file(tmp_path):
    state = _open(_volume(tmp_path, masks=False))
    _paint(state)
    assert SESSION_MANAGER.undo(state)
    assert SESSION_MANAGER.flush_autosave(state)
    assert [p.name for p in tmp_path.iterdir()] == ["vol.tif"]


def test_mask_from_scratch_does_not_replace_a_file_it_did_not_come_from(tmp_path):
    """Two sessions draw on one volume. The mask saved first is still somebody's work."""
    img, edited = _volume(tmp_path, masks=False), tmp_path / "vol_masks_edited.tif"
    first, second = _open(img), _open(img)
    _paint(first)
    SESSION_MANAGER.save_edited_mask(first)
    before = edited.read_bytes()
    _paint(second, label=6)
    with pytest.raises(FileExistsError):
        SESSION_MANAGER.save_edited_mask(second)
    assert edited.read_bytes() == before and "already exists" in second.save_error
    edited.unlink()
    assert SESSION_MANAGER.flush_autosave(second) and _saved(edited, label=6)


# ----- one mask file, edited in two sessions or by another program ----------

OTHERS = "vol_masks_edited.tif already exists and holds other cells"


@pytest.mark.parametrize("masks", [True, False])
def test_cells_of_another_session_are_never_replaced(tmp_path, masks):
    """The first one to save has the file, and the second one gets its labels as a download."""
    img, edited = _volume(tmp_path, masks=masks), tmp_path / "vol_masks_edited.tif"
    first, second = _open(img), _open(img)
    _paint(first)
    _paint(second, label=6, z=2)
    assert SESSION_MANAGER.flush_autosave(first)
    assert not SESSION_MANAGER.flush_autosave(second) and "other cells" in second.save_error
    _paint(first, label=7, z=1)                           # it goes on in its file
    assert SESSION_MANAGER.flush_autosave(first)
    labels = _sent(_press_save(second), edited.name, OTHERS, cells=1 + masks)
    assert _painted(labels, 6, 2) and not _painted(labels)
    assert _saved(edited) and _saved(edited, 7, 1) and not _saved(edited, 6, 2)
    # after the download, opening the volume again shows what is in the file, and edits it
    SESSION_MANAGER.set_image(second, img)
    assert np.array_equal(second.current_mask_volume, imageio.imread(edited))
    _paint(second, label=6, z=2)
    assert SESSION_MANAGER.flush_autosave(second)
    _paint(first, label=8, z=3)                           # and now the first one is behind
    assert not SESSION_MANAGER.flush_autosave(first)
    assert _saved(edited, 6, 2) and _saved(edited, 7, 1) and not _saved(edited, 8, 3)
    first.mask_unsaved = False


def test_an_edit_during_the_download_of_a_conflict_is_not_lost(tmp_path, monkeypatch):
    """It is not in the downloaded file, so it still counts as unsaved."""
    img, elsewhere = _volume(tmp_path), _volume(tmp_path, "elsewhere", masks=False)
    first, second = _open(img), _open(img)
    _paint(first)
    assert SESSION_MANAGER.flush_autosave(first)
    _paint(second, label=6, z=2)
    write = SESSION_MANAGER._write_mask_atomic

    def slow(*args, **kwargs):
        with ThreadPoolExecutor(1) as pool:               # the edit is a request of its own
            pool.submit(_paint, second, 7, 1).result(timeout=10)
        return write(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(SESSION_MANAGER, "_write_mask_atomic", slow)
        labels = _sent(_press_save(second), "vol_masks_edited.tif", OTHERS, cells=2)
    assert _painted(labels, 6, 2) and not _painted(labels, 7, 1)
    for image in (elsewhere, img):
        SESSION_MANAGER.set_image(second, image)
    assert _painted(second.current_mask_volume, 7, 1)
    _press_save(second)                                   # and this one has it


def test_edits_that_another_session_is_in_the_way_of_come_back(tmp_path):
    """Only in their own session: the others see the file."""
    img, elsewhere = _volume(tmp_path), _volume(tmp_path, "elsewhere", masks=False)
    first, second = _open(img), _open(img)
    _paint(first)
    _paint(second, label=6, z=2)
    for state in (first, second):
        SESSION_MANAGER.set_image(state, elsewhere)
    assert _painted(_open(img).current_mask_volume) and not _painted(_open(img).current_mask_volume, 6, 2)
    for _ in range(2):
        SESSION_MANAGER.set_image(second, img)
        assert _painted(second.current_mask_volume, 6, 2) and not _painted(second.current_mask_volume)
    SESSION_MANAGER.flush_all()                           # not when the server stops either
    assert _saved(tmp_path / "vol_masks_edited.tif") and not _saved(tmp_path / "vol_masks_edited.tif", 6, 2)
    _press_save(second)


def test_edits_of_two_sessions_that_cannot_be_saved_both_come_back(locked_folder, tmp_path):
    img, elsewhere = locked_folder / "vol.tif", _volume(tmp_path, "elsewhere", masks=False)
    first, second = _open(img), _open(img)
    _paint(first)
    _paint(second, label=6, z=2)
    for state in (first, second):
        SESSION_MANAGER.set_image(state, elsewhere)
    SESSION_MANAGER.set_image(second, img)
    assert _painted(second.current_mask_volume, 6, 2)
    assert _painted(_open(img).current_mask_volume)
    second.mask_unsaved = False


def test_a_mask_changed_by_another_program_is_not_replaced(tmp_path):
    state, img, _ = _setup(tmp_path)
    edited = tmp_path / "vol_masks_edited.tif"
    _paint(state)
    assert SESSION_MANAGER.flush_autosave(state)
    os.utime(edited, (1e9, 1e9))                          # only its time: the cells are the same
    _paint(state, label=6, z=2)
    assert SESSION_MANAGER.flush_autosave(state) and _saved(edited, 6, 2)
    tifffile.imwrite(edited, np.full((8, 30, 30), 9, np.uint8))
    before = edited.read_bytes()
    _paint(state, label=7, z=1)
    assert not SESSION_MANAGER.flush_autosave(state) and edited.read_bytes() == before
    edited.unlink()                                       # nothing is in the way any more
    assert SESSION_MANAGER.flush_autosave(state) and _saved(edited, 7, 1) and state.save_error is None


def test_edits_of_the_original_mask_do_not_replace_earlier_ones(tmp_path):
    """The original was opened by hand, although there are edits of it already."""
    state, img, masks = _setup(tmp_path)
    _paint(state)
    assert SESSION_MANAGER.flush_autosave(state)
    SESSION_MANAGER.set_mask(state, masks)
    _paint(state, label=6, z=2)
    assert not SESSION_MANAGER.flush_autosave(state)
    assert _painted(_sent(_press_save(state), "vol_masks_edited.tif", OTHERS), 6, 2)
    assert _saved(tmp_path / "vol_masks_edited.tif")


def test_of_the_sessions_that_save_at_once_one_wins(tmp_path):
    img = _volume(tmp_path)
    for _ in range(20):
        (tmp_path / "vol_masks_edited.tif").unlink(missing_ok=True)
        states = [_open(img) for _ in range(4)]
        for label, state in enumerate(states, 5):
            _paint(state, label=label)
        with ThreadPoolExecutor(4) as pool:
            saved = list(pool.map(SESSION_MANAGER.flush_autosave, states))
        assert saved.count(True) == 1
        assert _saved(tmp_path / "vol_masks_edited.tif", label=5 + saved.index(True))
        for state in states:
            state.mask_unsaved = False


# ----- a volume and a 2D image (its projection, for example) of one stem ----


@pytest.mark.parametrize("volume_first", [True, False])
def test_images_with_one_stem_keep_their_own_masks(tmp_path, volume_first):
    """The names of their masks are the same, so the second one to be saved gets another."""
    img, flat = _volume(tmp_path, masks=False), tmp_path / "vol.png"
    imageio.imwrite(flat, np.zeros((30, 30), np.uint8))

    def save_volume():
        state = _open(img)
        for label, z in ((5, 4), (6, 2)):                # (the second save goes to the same file)
            _paint(state, label, z)
            assert SESSION_MANAGER.flush_autosave(state), state.save_error

    flat_state = _open(flat)

    def save_flat():
        for label in (7, 9):
            SESSION_MANAGER.save_labels(flat_state, flat, np.full((30, 30), label, np.uint32))

    first, second = (save_volume, save_flat) if volume_first else (save_flat, save_volume)
    for save in (first, second, first):                  # each goes on in its own file
        save()
    assert {p.name for p in tmp_path.iterdir()} == {"vol.tif", "vol.png", "vol_masks.tif", "vol_masks_edited.tif"}
    volume = _open(img)
    assert _painted(volume.current_mask_volume) and _painted(volume.current_mask_volume, 6, 2)
    assert (SESSION_MANAGER.sidecar_mask_2d(_open(flat)) == 9).all()
    assert volume.files == [flat, img]
    # another session leaves both files alone
    saved = SESSION_MANAGER.save_labels(_open(flat), flat, np.full((30, 30), 4, np.uint32))
    assert saved["path"] == str(tmp_path / "vol.png_masks_edited.tif")
    assert (SESSION_MANAGER.sidecar_mask_2d(_open(flat)) == 4).all()
    assert (tifffile.imread(tmp_path / "vol_masks.tif") == 9).all()
    assert np.array_equal(_open(img).current_mask_volume, volume.current_mask_volume)


def test_a_mask_of_another_shape_hides_none(tmp_path):
    """vol_masks.png belongs to vol.png and vol_masks.tif to vol.tif. An edited mask of one
    must not be taken for that of the other, nor replaced by it."""
    labels = np.zeros((30, 30), np.uint8)
    labels[3:9, 3:9] = 1
    img, flat = _volume(tmp_path), tmp_path / "vol.png"
    imageio.imwrite(flat, np.zeros((30, 30), np.uint8))
    imageio.imwrite(tmp_path / "vol_masks.png", labels)
    state = _open(img)
    _paint(state)
    assert SESSION_MANAGER.save_edited_mask(state) == str(tmp_path / "vol_masks_edited.tif")
    state = _open(flat)
    assert SESSION_MANAGER.build_config(state)["hasSidecarMask"]
    assert np.array_equal(SESSION_MANAGER.sidecar_mask_2d(state), labels)
    (tmp_path / "vol_masks.png").unlink()                # the other two files are for the volume only
    assert not SESSION_MANAGER.build_config(state)["hasSidecarMask"]
    assert SESSION_MANAGER.sidecar_mask_2d(state) is None


def test_an_axis_of_length_1_makes_no_other_shape(tmp_path):
    """TIFF readers may leave it out, and other programs may add it."""
    tifffile.imwrite(tmp_path / "vol.tif", np.zeros((8, 1, 30), np.uint8))
    state = _open(tmp_path / "vol.tif")
    for label in (3, 4):
        SESSION_MANAGER.set_mask_slice(state, 0, np.full((1, 30), label, np.uint8).tobytes(), "uint8")
        assert SESSION_MANAGER.save_edited_mask(state) == str(tmp_path / "vol_masks_edited.tif")
        assert _open(tmp_path / "vol.tif").current_mask_volume.max() == label
    imageio.imwrite(tmp_path / "flat.png", np.zeros((20, 30), np.uint8))
    tifffile.imwrite(tmp_path / "flat_masks.tif", np.full((1, 20, 30), 5, np.uint8), metadata={"axes": "ZYX"})
    assert (SESSION_MANAGER.sidecar_mask_2d(_open(tmp_path / "flat.png")) == 5).all()


@pytest.mark.parametrize("axis", [0, 1, 3])
def test_a_mask_file_with_an_axis_of_length_1_is_opened(tmp_path, axis):
    """Other programs add one for the time or the channel."""
    img = _volume(tmp_path)
    labels = tifffile.imread(tmp_path / "vol_masks.tif")
    tifffile.imwrite(tmp_path / "vol_masks.tif", np.expand_dims(labels, axis))
    assert np.array_equal(_open(img).current_mask_volume, labels)


def test_an_edited_mask_that_cannot_be_read_is_not_replaced(tmp_path):
    """A share may not answer for a while. The original mask must not be edited in place of
    the edited one then, and the edits must not go to another file that nobody finds."""
    state, img, _ = _setup(tmp_path)
    edited = tmp_path / "vol_masks_edited.tif"
    _paint(state)
    assert SESSION_MANAGER.flush_autosave(state)
    before = edited.read_bytes()
    edited.chmod(0)
    if os.access(edited, os.R_OK):                        # Windows, or running as root
        pytest.skip("a file cannot be made unreadable here")
    _paint(state, label=6, z=2)
    assert not SESSION_MANAGER.flush_autosave(state) and "Permission denied" in state.save_error
    labels = _sent(_press_save(state), edited.name, f"{edited.name} cannot be read (Permission denied)", cells=3)
    assert np.array_equal(labels, state.current_mask_volume) and state.mask_unsaved
    second = _open(img)
    assert second.current_mask_volume is None
    edited.chmod(0o644)
    _paint(second, label=7, z=1)
    assert not SESSION_MANAGER.flush_autosave(second)     # it did not start from that file
    assert edited.read_bytes() == before
    assert SESSION_MANAGER.flush_autosave(state) and _saved(edited) and _saved(edited, 6, 2)
    assert len(list(tmp_path.iterdir())) == 3
    second.mask_unsaved = False


def test_the_labels_can_be_downloaded_when_their_file_is_damaged(tmp_path):
    """Another program was interrupted while it wrote the file."""
    state, img, _ = _setup(tmp_path)
    edited = tmp_path / "vol_masks_edited.tif"
    _paint(state)
    assert SESSION_MANAGER.flush_autosave(state)
    damaged = edited.read_bytes()[:4000]                  # the header is complete, the pixels are not
    edited.write_bytes(damaged)
    _paint(state, label=6, z=2)
    labels = _sent(_press_save(state), edited.name, f"{edited.name} cannot be read (", cells=3)
    assert np.array_equal(labels, state.current_mask_volume) and edited.read_bytes() == damaged
    assert state.mask_unsaved
    edited.unlink()
    assert SESSION_MANAGER.flush_autosave(state) and _saved(edited, 6, 2)


def test_a_drive_that_does_not_answer_is_not_a_missing_file(tmp_path, monkeypatch):
    """Another window saved its cells while the drive was slow: they must not be replaced."""
    state, img, _ = _setup(tmp_path)
    edited = tmp_path / "vol_masks_edited.tif"
    tifffile.imwrite(edited, np.ones((8, 30, 30), np.uint8), photometric="minisblack")
    before, stat = edited.read_bytes(), os.stat

    def slow(path, *args, **kwargs):
        if str(path) == str(edited):
            raise TimeoutError(errno.ETIMEDOUT, "Operation timed out")
        return stat(path, *args, **kwargs)

    _paint(state)
    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", slow)
        assert not SESSION_MANAGER.flush_autosave(state)
    assert "cannot be read (Operation timed out)" in state.save_error
    assert edited.read_bytes() == before
    state.mask_unsaved = False


def test_a_volume_given_by_a_relative_path_keeps_an_edit_that_cannot_be_saved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OCDKIT_VIEWER_SAMPLE_IMAGE", _volume(tmp_path, masks=False).name)
    manager = SessionManager(ttl_seconds=0)
    state = manager.get_or_create(None)
    _paint(state, manager=manager)
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_write_mask_atomic", lambda *a, **k: 1 / 0)
        manager.set_image(state, _volume(tmp_path, "other"))
    assert _painted(manager.get_or_create(None).current_mask_volume)
    manager.flush_all()


def test_a_file_that_belongs_to_another_image_is_never_replaced(tmp_path):
    """Not even when both names are taken, or when it appears during the save."""
    img = _volume(tmp_path, masks=False)
    names = tmp_path / "vol_masks_edited.tif", tmp_path / "vol.tif_masks_edited.tif"
    for path in names:
        tifffile.imwrite(path, np.ones((8, 20, 20), np.uint8))
    before = [path.read_bytes() for path in names]
    state = _open(img)
    assert state.current_mask_volume is None
    _paint(state)
    with pytest.raises(FileExistsError):
        SESSION_MANAGER.save_edited_mask(state)
    with pytest.raises(FileExistsError):
        SESSION_MANAGER._write_mask_atomic(names[0], state.current_mask_volume)
    reason = f"{names[1].name} already exists and holds the cells of another image"
    assert np.array_equal(_sent(_press_save(state), names[1].name, reason, cells=1), state.current_mask_volume)
    assert [path.read_bytes() for path in names] == before and "already exists" in state.save_error
    names[1].unlink()
    assert SESSION_MANAGER.flush_autosave(state) and _saved(names[1])
    assert names[0].read_bytes() == before[0]
