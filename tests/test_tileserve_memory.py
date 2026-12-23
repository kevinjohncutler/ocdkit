"""Images that figures keep for zooming stay within one memory limit."""
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.tileserve import server  # noqa: E402

MB = 2**20
NOISE = np.random.default_rng(0).bytes(8 * MB)           # does not get smaller when compressed


@pytest.fixture(autouse=True)
def empty_store(monkeypatch):
    """Start without sources, and give back those of other tests afterwards."""
    monkeypatch.setattr(server, "_SOURCES", {})
    monkeypatch.setattr(server, "_CONTENT_SIDS", {})
    monkeypatch.setattr(server, "_LAST_REQUESTED", None)


@pytest.fixture
def limit(monkeypatch):
    return lambda mb: monkeypatch.setenv("OCDKIT_TILESERVE_MAX_MB", str(mb))


@pytest.fixture(scope="module")
def client():
    with TestClient(server.make_app()) as c:
        yield c


def figure(size=MB):
    """A source as image_grid makes it, with one full-size image attached."""
    sid = server.register_pending(1, 1, ["_hires"], evictable=True)
    server.attach(sid, "hires0", NOISE[:size])
    return sid


def held():
    return sum(s.nbytes for s in server._SOURCES.values())


def is_gone(client, sid, name="hires0"):
    reply = client.get(f"/attach/{sid}/{name}")
    assert reply.status_code == (204 if reply.headers.get("x-tileserve-gone") else 200)
    return "x-tileserve-gone" in reply.headers


def test_figures_stay_under_the_limit(client, limit):
    limit(20)
    sids = []
    for _ in range(50):
        sids.append(figure())
        assert held() <= 20 * MB
    assert held() == 20 * MB                             # nothing is dropped too early
    assert list(server._SOURCES) == sids[-20:]
    assert not is_gone(client, sids[-1])
    assert is_gone(client, sids[0])


def test_drops_what_was_used_longest_ago(client, limit):
    limit(3)
    a, b, c = figure(), figure(), figure()
    assert not is_gone(client, a)                        # a page still shows the oldest one
    d = figure()
    assert set(server._SOURCES) == {a, c, d}


def test_last_requested_and_current_figure_are_kept_over_the_limit(client, limit):
    limit(3)
    on_screen, other = figure(2 * MB), figure()
    assert not is_gone(client, on_screen)
    current = figure(4 * MB)
    assert set(server._SOURCES) == {on_screen, current}
    server.attach(current, "hires1", NOISE[:4 * MB])     # one figure larger than the limit
    assert not is_gone(client, current) and not is_gone(client, current, "hires1")


def test_figure_without_images_yet_is_not_dropped(limit):
    limit(1)
    waiting = server.register_pending(1, 1, ["_hires"], evictable=True)
    figure(5 * MB)
    assert server.get_source(waiting) is not None


def test_sources_of_other_programs_are_not_dropped(limit):
    limit(1)
    filled = server.register(1024, 512, {"a": np.zeros((512, 1024), np.float32)})
    pending = server.register_pending(1024, 512, ["a"])
    server.fill(pending, "a", np.zeros((512, 1024), np.float32))
    server.attach(pending, "overlay", bytes(3 * MB))
    sids = [figure() for _ in range(3)]
    assert set(server._SOURCES) == {filled, pending, sids[-1]}


def test_every_kind_of_figure_source_can_be_dropped(client, limit):
    from ocdkit.io import figure_server

    class Image(figure_server.Source):
        content_type = "image/png"

        def __init__(self, value):
            self.value = value

        def get_bytes(self):
            return bytes([self.value]) * MB

    limit(3)
    urls = [figure_server.register(Image(i)) for i in range(4)]
    sids = [u.split("/")[-2] for u in urls]
    assert len(set(sids)) == 4                           # one source per image
    assert list(server._SOURCES) == sids[1:]
    assert figure_server.register(Image(3)) == urls[3]   # the same picture is held once
    assert list(server._SOURCES) == sids[1:]
    tile, label = server.register_array(np.ones((512, 512), np.float32))
    assert list(server._SOURCES) == [*sids[2:], tile]
    assert client.get(f"/tile/{tile}/{label}/99").status_code == 200
    figure(3 * MB)
    assert set(server._SOURCES) - {tile} == {list(server._SOURCES)[-1]}


def test_redrawing_a_figure_stops_growing(limit):
    from ocdkit.plot.image_grid import image_grid
    limit(9)
    images = [np.random.default_rng(i).random((512, 512, 3), np.float32) for i in range(2)]
    sizes = []
    for _ in range(6):
        known = set(server._SOURCES)
        image_grid(images)
        (sid,) = set(server._SOURCES) - known
        deadline = time.time() + 20                      # the images are attached by threads
        while time.time() < deadline and {"hires0", "hires1"} - set(server._SOURCES[sid].attachments):
            time.sleep(0.02)
        sizes.append(held() / MB)
    assert max(sizes) <= 9, sizes


def test_replaced_attachment_replaces_its_compressed_copy(client):
    sid = figure()
    for fill in (b"a", b"b"):
        blob = fill * MB
        server.attach(sid, "mask", blob)
        packed = client.get(f"/attach/{sid}/mask", headers={"accept-encoding": "gzip"})
        plain = client.get(f"/attach/{sid}/mask", headers={"accept-encoding": "identity"})
        assert packed.headers["content-encoding"] == "gzip"
        assert "content-encoding" not in plain.headers
        assert packed.content == plain.content == blob


def test_compressed_copy_counts(client, limit):
    noisy = np.random.default_rng(0).integers(0, 16, MB, np.uint8).tobytes()    # shrinks to a bit over half
    old, new = figure(), server.register_pending(1, 1, ["_hires"], evictable=True)
    server.attach(new, "mask", noisy)
    limit(2)
    assert client.get(f"/attach/{new}/mask", headers={"accept-encoding": "gzip"}).status_code == 200
    assert set(server._SOURCES) == {new} and held() > 1.4 * MB


@pytest.mark.parametrize("clear", [server.drop, lambda sid: server.reset_server()])
def test_drop_and_reset_forget_everything(clear):
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    sid, label = server.register_array(array)
    server.register_lazy(sid, "later", lambda: None)
    clear(sid)
    assert server._SOURCES == {} and server._CONTENT_SIDS == {}
    again, _ = server.register_array(array)
    assert again != sid and server.get_source(again).ready(label)


def test_missing_data_of_a_known_source_is_not_gone(client):
    sid = server.register_pending(8, 8, ["a"])
    for path in (f"/tile/{sid}/a/0", f"/attach/{sid}/hires0", f"/encode/{sid}/hires0"):
        reply = client.get(path)
        assert reply.status_code == 204 and "x-tileserve-gone" not in reply.headers


@pytest.mark.parametrize("path, status", [
    ("/attach/0123456789ab/hires0", 204), ("/encode/0123456789ab/hires0", 204),
    ("/tile/0123456789ab/a/0", 404), ("/info/0123456789ab", 404), ("/layout/0123456789ab", 404),
])
def test_unknown_source_says_that_it_is_gone(client, path, status):
    reply = client.get(path)
    assert reply.status_code == status and reply.headers["x-tileserve-gone"] == "1"


def test_deferred_layer_is_made_once(client):
    sid, runs = server.register_pending(4, 4, ["a"]), []

    def make():
        runs.append(1)
        return np.ones((4, 4), np.float32), {"mode": "intensity", "lo": 0.0, "hi": 1.0}

    server.register_lazy(sid, "a", make)
    deadline = time.time() + 10
    while client.get(f"/tile/{sid}/a/0").status_code == 204 and time.time() < deadline:
        time.sleep(0.01)
    assert client.get(f"/tile/{sid}/a/0").status_code == 200 and runs == [1]


@pytest.mark.parametrize("value, memory_gb, expected_mb", [
    ("500", 64, 500), ("0.5", 64, 0.5), (None, 64, 2048), (None, 4, 1024), ("many", 4, 1024), ("inf", 4, np.inf),
])
def test_limit_in_use(monkeypatch, value, memory_gb, expected_mb):
    monkeypatch.setattr(server, "_system_memory", lambda: memory_gb * 1024 * MB)
    if value is None:
        monkeypatch.delenv("OCDKIT_TILESERVE_MAX_MB", raising=False)
    else:
        monkeypatch.setenv("OCDKIT_TILESERVE_MAX_MB", value)
    assert server._max_bytes() == expected_mb * MB


def test_system_memory_is_plausible():
    assert 2**28 < server._system_memory() < 2**50
