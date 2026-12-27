"""Images sent by the browser: each upload stays apart, and lasts as long as the server."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
imageio = pytest.importorskip("imageio.v2")
tifffile = pytest.importorskip("tifffile")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.session import SESSION_COOKIE_NAME, SESSION_MANAGER  # noqa: E402
from ocdkit.viewer.state_store import STATE_STORE  # noqa: E402
from ocdkit.viewer.uploads import remove_uploads, save_upload  # noqa: E402

from .test_cli_plugins import MODULE, SRC, running_server  # noqa: E402


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def _png(value):
    image = np.full((24, 32), value, np.uint8)
    image[-1, -2:] = 0, 255              # the viewer stretches the values it finds to 0..255
    data = io.BytesIO()
    imageio.imwrite(data, image, format="png")
    return data.getvalue()


def _session():
    return SESSION_MANAGER.get_or_create(None).session_id


def _upload(client, session, value, name="image.png", **extra):
    """Send an image of gray value ``value``; the page's config for it."""
    r = client.post("/api/upload_image", data={"sessionId": session, **extra},
                    files={"file": (name, _png(value), "image/png")})
    assert r.status_code == 200, r.text
    return r.json()["config"]


def _open(client, session, **target):
    r = client.post("/api/open_image", json={"sessionId": session, **target})
    assert r.status_code == 200, r.text
    return r.json()["config"]


def _value(session):
    return int(SESSION_MANAGER.get(session).current_image.flat[0])


def _names(config):
    return [entry["name"] for entry in config["directoryEntries"]]


def test_uploads_with_the_same_name_stay_apart(client):
    session = _session()
    first = _upload(client, session, 90)
    edits = f"/api/state/{first['savedState']['key']}"
    assert client.put(edits, params={"base": 0, "page": "one"}, content=b"cells of the first").is_success
    second = _upload(client, session, 200)
    assert second["imagePath"] != first["imagePath"]
    assert second["imageName"] == first["imageName"] == "image.png"
    assert not second["savedState"]["exists"]
    assert _value(session) == 200
    again = _open(client, session, path=first["imagePath"])
    assert again["savedState"]["exists"] and client.get(edits).content == b"cells of the first"
    assert _value(session) == 90


def _restart():
    """What a stop and a start of the server do to its uploads and sessions."""
    remove_uploads()
    SESSION_MANAGER._sessions.clear()


@pytest.mark.parametrize("restart", [False, True])
def test_edits_are_found_when_the_same_file_is_sent_again(client, restart):
    session = _session()
    first = _upload(client, session, 30)
    key = first["savedState"]["key"]
    assert client.put(f"/api/state/{key}", params={"base": 0, "page": "one"}, content=b"my cells").is_success
    _upload(client, session, 31)
    if restart:
        _restart()
        assert not Path(first["imagePath"]).exists()
    again = _upload(client, session, 30)
    assert again["imagePath"] != first["imagePath"]
    assert again["savedState"] == {"key": key, "exists": True}
    client.delete(f"/api/state/{key}")
    assert _upload(client, session, 30, "other.png")["savedState"]["key"] != key


def _upload_stack(client, session, name="stack.tif", value=0, **extra):
    data = io.BytesIO()
    tifffile.imwrite(data, np.full((6, 20, 30), value, np.uint8))
    r = client.post("/api/upload_image", data={"sessionId": session, **extra}, files={"file": (name, data.getvalue())})
    assert r.status_code == 200, r.text
    return r.json()["config"]


def _paint(client, session, z):
    stroke = np.zeros((20, 30), np.uint8)
    stroke[4:9, 4:9] = 1
    assert client.post(f"/api/paint_sphere/{session}?z={z}", content=stroke.tobytes()).json()["ok"]


def _labels(session):
    return SESSION_MANAGER.get(session).current_mask_volume


@pytest.mark.parametrize("saved_before", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_labels_of_a_stack_are_found_when_it_is_sent_again(client, monkeypatch, tmp_path, restart, saved_before):
    """As the edits on a 2D image: in the same private folder, by name and content."""
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path / "state"))
    session = _session()
    first = _upload_stack(client, session)
    _paint(client, session, 2)
    if saved_before:
        assert client.post(f"/api/save_mask/{session}").json()["name"] == "stack_masks.tif"
        _paint(client, session, 3)
    drawn = _labels(session).copy()
    other = _upload_stack(client, session, "other.tif")
    assert not other["hasVolumeMask"]
    if restart:
        SESSION_MANAGER.flush_all()                       # (as at the end of the server)
        _restart()
        assert not Path(first["imagePath"]).exists()
    assert not _upload_stack(client, session, value=1)["hasVolumeMask"]
    assert _upload_stack(client, session)["hasVolumeMask"]
    assert np.array_equal(_labels(session), drawn)
    file, = (tmp_path / "state" / "edits").iterdir()
    assert os.name == "nt" or file.parent.stat().st_mode & 0o77 == 0
    _paint(client, session, 5)                            # and it goes on in the same file
    assert client.post(f"/api/save_mask/{session}?pending=1").json() == {"ok": True}
    assert np.array_equal(tifffile.imread(file), _labels(session)) and _labels(session)[5].any()
    assert len(list(file.parent.iterdir())) == 1


def test_labels_of_a_stack_with_a_mask_file_are_found_again(client):
    """The mask file came with the stack, in one folder, and stays as it is."""
    session = _session()

    def send():
        _upload_stack(client, session, "a_masks.tif", 1, batch="1")
        _upload_stack(client, session, "a.tif", batch="1")

    send()
    assert _labels(session).all()
    client.post(f"/api/fill_label/{session}?label=1&erase=1")
    _paint(client, session, 4)
    SESSION_MANAGER.flush_all()
    _restart()
    send()
    assert np.flatnonzero(_labels(session).any((1, 2))).tolist() == [4]


def test_labels_of_a_stack_share_the_space_for_saved_edits(client, monkeypatch, tmp_path):
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path / "state"))
    session = _session()
    first = _upload(client, session, 40)["savedState"]["key"]
    client.put(f"/api/state/{first}", params={"base": 0, "page": "one"}, content=b"x" * 5000)
    os.utime(tmp_path / "state" / "edits" / first, (1e9, 1e9))
    monkeypatch.setattr(STATE_STORE, "max_bytes", 5500)
    _upload_stack(client, session, value=2)
    _paint(client, session, 1)
    SESSION_MANAGER.flush_all()                           # the oldest edits make room
    assert [path.suffix for path in (tmp_path / "state" / "edits").iterdir()] == [".tif"]
    monkeypatch.setattr(STATE_STORE, "max_bytes", 100)
    _paint(client, session, 2)
    answer = client.post(f"/api/save_mask/{session}?pending=1")
    assert answer.status_code == 500
    assert answer.json()["detail"] == "stack_masks_edited.tif: they are larger than the space for saved edits"
    assert client.post(f"/api/save_mask/{session}").json()["cells"] == 2     # Save still downloads them
    SESSION_MANAGER.get(session).mask_unsaved = False


def test_two_sessions_on_one_uploaded_stack(client):
    one, two = _session(), _session()
    for session in (one, two):
        _upload_stack(client, session, value=3)
    _paint(client, one, 1)
    _paint(client, two, 2)
    assert client.post(f"/api/save_mask/{one}?pending=1").is_success
    assert "stack_masks_edited.tif: already exists and holds other cells" in client.post(
        f"/api/save_mask/{two}?pending=1").json()["detail"]
    # sent again, the stack still has the edits that wait in this session, until they are downloaded
    _upload_stack(client, two, value=3)
    assert np.flatnonzero(_labels(two).any((1, 2))).tolist() == [2]
    assert "tiff" in client.post(f"/api/save_mask/{two}").json()
    _upload_stack(client, two, value=3)
    assert np.array_equal(_labels(two), _labels(one))


def test_an_open_page_goes_on_after_a_restart(client):
    """It sends the id that it has, and a reload sends the same one as a cookie."""
    session = _session()
    _upload(client, session, 30)
    _restart()
    assert _upload(client, session, 31)["sessionId"] == session
    client.cookies.set(SESSION_COOKIE_NAME, session)
    page = client.get("/").text
    assert session in page and _value(session) == 31
    for made_up in ("", "x", "a b" * 9, "x" * 5000):
        assert SESSION_MANAGER.get_or_create(made_up).session_id not in (made_up, session)


def test_an_upload_is_hashed_once(client, monkeypatch):
    hashed, file_digest = [], hashlib.file_digest
    monkeypatch.setattr(hashlib, "file_digest", lambda *args: hashed.append(1) or file_digest(*args))
    session = _session()
    config = _upload(client, session, 32)
    for _ in range(3):
        assert _open(client, session, path=config["imagePath"])["savedState"] == config["savedState"]
    assert len(hashed) == 1


def test_sessions_do_not_see_each_others_uploads(client):
    one, two = _session(), _session()
    mine = _upload(client, one, 90, "mine.png", batch="1")
    yours = _upload(client, two, 200, "yours.png", batch="1")
    assert _names(mine) == ["mine.png"] and _names(yours) == ["yours.png"]


def test_images_of_one_picked_folder_stay_together(client):
    session = _session()
    _upload(client, session, 50, "a.png", batch="1")
    config = _upload(client, session, 90, "b.png", batch="1")
    assert _names(config) == ["a.png", "b.png"]
    assert _open(client, session, direction="prev")["imageName"] == "a.png"
    assert _value(session) == 50
    # another folder with the same names comes after it
    config = _upload(client, session, 200, "a.png", batch="2")
    assert _names(config) == ["a.png", "b.png", "a.png"] and config["directoryIndex"] == 2


@pytest.mark.parametrize("evicted", [False, True])
def test_earlier_uploads_stay_in_the_image_list(client, evicted):
    """Each one has its own folder. The images are listed in the order in which they were sent."""
    session = _session()
    sent = [_upload(client, session, 40, "z.png"), _upload(client, session, 60, "folder.png", batch="1"),
            _upload_stack(client, session, "stack.tif"), _upload(client, session, 80, "a.png")]
    if evicted:                                           # after an hour without a request, for example
        SESSION_MANAGER._sessions.clear()
        SESSION_MANAGER.get_or_create(session)
    steps = [("prev", config) for config in sent[2::-1]] + [("next", config) for config in sent[1:]]
    for step, config in steps:                            # back to the first one, and forward again
        found = _open(client, session, direction=step)
        assert found["imagePath"] == config["imagePath"]
        assert _names(found) == ["z.png", "folder.png", "stack.tif", "a.png"]
        assert (found["hasPrev"], found["hasNext"]) == (config != sent[0], config != sent[3])


def test_no_upload_replaces_another(client):
    session = _session()
    first = _upload(client, session, 90, batch="1")
    _upload(client, session, 200, batch="1")
    assert _value(session) == 200
    _open(client, session, path=first["imagePath"])
    assert _value(session) == 90


def test_half_an_upload_is_not_kept(tmp_path, monkeypatch):
    """When the disk is full, the other images of the folder stay the only ones listed."""
    class Source(io.BytesIO):
        def read(self, *args):
            if self.tell():
                raise OSError(28, "No space left on device")
            return super().read(10)

    monkeypatch.setenv("OCDKIT_VIEWER_UPLOAD_DIR", str(tmp_path))
    first = save_upload(io.BytesIO(_png(90)), "a.png", batch="1")
    with pytest.raises(OSError, match="No space"):
        save_upload(Source(_png(200)), "b.png", batch="1")
    assert [p.name for p in first.parent.iterdir()] == ["a.png"]


def test_other_requests_do_not_wait_for_an_upload(client, monkeypatch):
    """Reading an image takes a while, so it must not run on the server's event loop."""
    on_event_loop = []
    set_image = SESSION_MANAGER.set_image

    def watched(state, path):
        try:
            asyncio.get_running_loop()
            on_event_loop.append(path)
        except RuntimeError:
            pass
        set_image(state, path)

    monkeypatch.setattr(SESSION_MANAGER, "set_image", watched)
    _upload(client, _session(), 90)
    assert not on_event_loop


SCRIPT = '''
import io, sys
from pathlib import Path
import imageio.v2 as imageio, numpy as np
from fastapi.testclient import TestClient
from ocdkit.viewer.app import create_app
from ocdkit.viewer.session import SESSION_MANAGER
if sys.argv[1:] == ["upload"]:
    data = io.BytesIO(); imageio.imwrite(data, np.zeros((8, 8), np.uint8), format="png")
    r = TestClient(create_app()).post("/api/upload_image", files={"file": ("a.png", data.getvalue())},
                                      data={"sessionId": SESSION_MANAGER.get_or_create(None).session_id})
    assert Path(r.json()["config"]["imagePath"]).exists()
    print("uploaded")
'''


@pytest.mark.parametrize("args, printed", [([], ""), (["upload"], "uploaded")])
def test_nothing_is_left_in_the_temporary_folder(tmp_path, args, printed):
    env = dict(os.environ, PYTHONPATH=str(SRC), OCDKIT_VIEWER_ALLOWED_HOSTS="testserver",
               **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_path)))
    r = subprocess.run([sys.executable, "-c", SCRIPT, *args], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=120)
    assert (r.returncode, r.stdout.strip()) == (0, printed), r.stderr
    assert not list(tmp_path.glob("ocdkit_upload_*"))


@pytest.mark.skipif(os.name == "nt", reason="the test can only kill the server there")
@pytest.mark.parametrize("reload", ["--reload", "--no-reload"])
def test_uploads_last_as_long_as_the_server(tmp_path, monkeypatch, reload):
    plugin = tmp_path / "plugin_to_try.py"
    plugin.write_text(MODULE, encoding="utf-8")
    os.utime(plugin, (1e9, 1e9))         # the reloader compares times in whole seconds
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("OCDKIT_LOG_LEVEL", "DEBUG")        # shows the starts of the server
    form = (b'--x\r\nContent-Disposition: form-data; name="sessionId"\r\n\r\nnew\r\n'
            b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.png"\r\n\r\n'
            + _png(90) + b"\r\n--x--\r\n")

    def get(route, *args):
        with urllib.request.urlopen(urllib.request.Request(url + route, *args), timeout=20) as r:
            return r.read().decode()

    with running_server(tmp_path, reload, "--plugin", "plugin_to_try:plugin") as (url, log):
        config = json.loads(get("/api/upload_image", form, {
            "Content-Type": "multipart/form-data; boundary=x"}))["config"]
        path = Path(config["imagePath"])
        assert tmp_path in path.parents
        if reload == "--reload":
            plugin.write_text(MODULE + "\n# changed\n", encoding="utf-8")
            end = time.time() + 60
            while log.read_text(errors="replace").count("Application startup complete") < 2:
                assert time.time() < end, log.read_text(errors="replace")
                time.sleep(0.1)
        page = get("/", None, {"Cookie": f"{SESSION_COOKIE_NAME}={config['sessionId']}"})
        assert re.search(r'"imageName":\s*"a.png"', page)
    assert not path.exists()
    assert not list(tmp_path.glob("ocdkit_upload_*"))
