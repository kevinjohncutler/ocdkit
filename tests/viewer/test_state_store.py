"""The edits on a 2D image outlive the server, and no save replaces edits it has not seen."""

from __future__ import annotations

import asyncio
import errno
import gc
import gzip
import json
import os
import stat
import tracemalloc

import imageio.v2 as imageio
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.exceptions import NotFound  # noqa: E402
from ocdkit.viewer.session import SESSION_COOKIE_NAME, SESSION_MANAGER  # noqa: E402
from ocdkit.viewer.state_store import (  # noqa: E402
    STATE_STORE,
    EditedElsewhere,
    EditsTooLarge,
    NotStored,
    StateStore,
)


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    """The folder of the store, new for every test."""
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


@pytest.fixture
def client():
    return TestClient(create_app())


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "cells.png"
    imageio.imwrite(path, np.arange(64, dtype=np.uint8).reshape(8, 8))
    return path


def page_config(client) -> dict:
    """The config in the page that a browser gets for ``GET /``."""
    text = client.get("/").text
    start = "window.__VIEWER_CONFIG__ = "
    return json.JSONDecoder().raw_decode(text, text.index(start) + len(start))[0]


def open_image(client, path) -> dict:
    session = page_config(client)["sessionId"]
    answer = client.post("/api/open_image", json={"sessionId": session, "path": str(path)})
    assert answer.status_code == 200, answer.text
    return answer.json()["config"]


def put(client, key, body=b"edits", base=0, page="one"):
    return client.put(f"/api/state/{key}", params={"base": base, "page": page}, content=body)


# -- over a reload, an idle hour, and a restart ----------------------------


def test_edits_come_back_after_a_restart(client, image):
    config = open_image(client, image)
    assert config["savedState"]["exists"] is False
    assert put(client, config["savedState"]["key"]).json() == {"ok": True, "revision": 1}

    SESSION_MANAGER._sessions.clear()  # all that a server has in memory
    config = page_config(client)
    assert config["imagePath"] == str(image)
    assert config["savedState"]["exists"] is True
    stored = client.get(f"/api/state/{config['savedState']['key']}")
    assert stored.content == b"edits"
    assert stored.headers["X-Revision"] == "1"


def test_the_browser_is_told_about_compressed_edits(client, image):
    key = open_image(client, image)["savedState"]["key"]
    for revision, body in enumerate((gzip.compress(b"edits"), b"edits")):
        put(client, key, body, base=revision)
        stored = client.get(f"/api/state/{key}")
        assert stored.content == b"edits"
        assert stored.headers.get("Content-Encoding") == (None if body == b"edits" else "gzip")


def test_edits_come_back_after_an_idle_hour(client, image):
    config = open_image(client, image)
    put(client, config["savedState"]["key"])
    SESSION_MANAGER._sessions[config["sessionId"]].last_seen -= 3700
    config_after = page_config(client)
    assert config_after["sessionId"] == config["sessionId"]
    assert config_after["savedState"] == {"key": config["savedState"]["key"], "exists": True}


def test_a_page_can_save_while_its_session_is_gone(client, image):
    key = open_image(client, image)["savedState"]["key"]
    SESSION_MANAGER._sessions.clear()
    assert put(TestClient(client.app), key).status_code == 200


def test_the_page_does_not_embed_the_edits(client, image):
    key = open_image(client, image)["savedState"]["key"]
    before = len(client.get("/").content)
    put(client, key, os.urandom(5_000_000))
    assert abs(len(client.get("/").content) - before) < 1000


def test_browsers_do_not_share_edits_on_the_sample_image(client):
    one = page_config(client)
    other = page_config(TestClient(client.app))
    assert one["imagePath"] is None and other["imagePath"] is None
    assert one["savedState"]["key"] != other["savedState"]["key"]


# -- two pages on one image ------------------------------------------------


def test_a_save_never_replaces_edits_it_has_not_seen(client):
    key = STATE_STORE.key("/images/a.png")
    assert put(client, key, b"first", page="one").json()["revision"] == 1
    refused = put(client, key, b"other", page="two")
    assert refused.status_code == 409
    assert refused.json() == {"ok": False, "error": "another window has saved other edits",
                              "detail": {"revision": 1}}
    assert client.get(f"/api/state/{key}").content == b"first"
    assert put(client, key, b"other", base=1, page="two").json()["revision"] == 2
    assert put(client, key, b"first again", base=1, page="one").status_code == 409


def test_a_page_whose_last_answer_was_lost_is_not_another_window(client):
    key = STATE_STORE.key("/images/a.png")
    put(client, key, b"first")
    assert put(client, key, b"second", base=0).json()["revision"] == 2


# -- files -----------------------------------------------------------------


def files(folder):
    return sorted((folder / "edits").iterdir())


def save(store, image, body, base=0, page="one"):
    async def chunks():
        for start in range(0, len(body), 65536):
            yield body[start:start + 65536]

    return asyncio.run(store.save(store.key(image), chunks(), base, page))


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such modes")
def test_only_the_user_can_read_the_files(folder):
    save(STATE_STORE, "/images/a.png", b"edits")
    (file,) = files(folder)
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    assert stat.S_IMODE(file.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


@pytest.mark.parametrize("damage", [
    lambda data: data[:-5],              # cut off
    lambda data: data[:3],
    lambda data: b"",
    lambda data: b"\0" * len(data),      # what a power loss can leave
])
def test_a_damaged_file_is_ignored(client, folder, image, damage):
    config = open_image(client, image)
    key = config["savedState"]["key"]
    put(client, key, b"x" * 1000)
    (file,) = files(folder)
    file.write_bytes(damage(file.read_bytes()))
    assert client.get("/").status_code == 200
    assert client.get(f"/api/state/{key}").status_code == 404
    assert put(client, key, b"new", page="two").json()["revision"] == 1


def test_the_oldest_edits_make_room_but_never_those_just_saved(folder):
    store = StateStore(max_bytes=3000)
    for n, name in enumerate("abc"):
        save(store, name, b"x" * 900)
        os.utime(folder / "edits" / store.key(name), (n, n))
    save(store, "a", b"y" * 900, base=1)     # used again, so b is the oldest now
    save(store, "d", b"x" * 1700)
    assert [name for name in "abcd" if store.exists(store.key(name))] == ["a", "d"]
    assert store.load(store.key("d"))[1] == b"x" * 1700


def test_a_save_above_the_limit_is_refused_and_leaves_nothing(folder):
    store = StateStore(max_bytes=100_000)
    save(store, "a", b"x" * 100_000)
    with pytest.raises(EditsTooLarge):
        save(store, "a", b"x" * 100_001, base=1)
    assert store.load(store.key("a")) == (1, b"x" * 100_000)
    assert len(files(folder)) == 1


def test_a_full_disk_keeps_the_last_save_and_gives_the_reason(folder, monkeypatch):
    save(STATE_STORE, "a", b"first")

    def full(_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", full)
    with pytest.raises(NotStored, match="No space left on device"):
        save(STATE_STORE, "a", b"second", base=1)
    assert STATE_STORE.load(STATE_STORE.key("a")) == (1, b"first")
    assert len(files(folder)) == 1


def test_a_save_may_be_larger_than_a_json_request(client):
    body = bytes(70_000_000)  # above the limit of the JSON routes
    key = STATE_STORE.key("/images/large.png")
    assert put(client, key, body).status_code == 200
    assert client.get(f"/api/state/{key}").content == body


def test_no_edits_stay_in_memory(client, tmp_path):
    images = []
    for n in range(20):
        images.append(tmp_path / f"{n}.png")
        imageio.imwrite(images[-1], np.full((8, 8), n, np.uint8))
    client.get("/")
    tracemalloc.start()
    try:
        for path in images:
            put(client, open_image(client, path)["savedState"]["key"], bytes(2_000_000))
        gc.collect()  # the requests that the test client has made
        # Only blocks as large as parts of an edit: a package can be imported meanwhile.
        blocks = [trace.size for trace in tracemalloc.take_snapshot().traces]
        assert sum(size for size in blocks if size >= 50_000) < 4_000_000
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("key", ["", "..", "a" * 63, "../" + "a" * 61, "A" * 64])
def test_only_keys_of_images_are_accepted(key):
    with pytest.raises(NotFound):
        STATE_STORE.load(key)


def test_deleting_the_edits_of_one_image_keeps_the_others(client):
    keys = [STATE_STORE.key(name) for name in ("/images/a.png", "/images/b.png")]
    for key in keys:
        put(client, key)
    assert client.delete(f"/api/state/{keys[0]}").json() == {"ok": True}
    assert client.get(f"/api/state/{keys[0]}").status_code == 404
    assert client.get(f"/api/state/{keys[1]}").status_code == 200
    assert client.delete(f"/api/state/{keys[0]}").status_code == 200


def test_the_conflict_is_an_api_error():
    save(STATE_STORE, "a", b"first")
    with pytest.raises(EditedElsewhere):
        save(STATE_STORE, "a", b"other", page="two")


def test_the_viewer_opens_without_a_place_for_its_files(client, tmp_path, monkeypatch, image):
    (tmp_path / "file").write_text("not a folder")
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path / "file" / "state"))
    config = open_image(client, image)
    assert config["savedState"]["exists"] is False
    refused = put(client, config["savedState"]["key"])
    assert refused.status_code == 507 and refused.json()["error"]
    assert client.cookies.get(SESSION_COOKIE_NAME) == config["sessionId"]
