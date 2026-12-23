"""Slow work does not hold up other requests.

Confirms that the FastAPI event loop stays responsive even when a plugin's
``run()`` function takes a long time (issue #3). Without ``await asyncio.to_thread``,
the event loop would be blocked and a concurrent ``GET /api/plugins``
request would queue behind segmentation. The same for edits of a volume, which run in
the order in which they arrive, and for a new tab that reads a large image.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer import SegmentationPlugin, WidgetSpec  # noqa: E402
from ocdkit.viewer.app import _autoload_plugins, create_app  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER  # noqa: E402


def _slow_plugin(sleep_seconds: float = 0.5):
    def _run(image, params):
        time.sleep(sleep_seconds)
        return np.zeros(image.shape[:2], dtype=np.int32)
    return SegmentationPlugin(
        name="slow_test",
        version="0.1.0",
        widgets=[WidgetSpec("noop", "Noop", "toggle", default=False)],
        run=_run,
    )


@pytest.fixture
def slow_client():
    REGISTRY.clear()
    REGISTRY.register(_slow_plugin())
    ACTIVE_PLUGIN.select("slow_test")
    yield TestClient(create_app())
    ACTIVE_PLUGIN.reset_cache()
    ACTIVE_PLUGIN.select(None)
    REGISTRY.clear()
    _autoload_plugins()


def test_event_loop_stays_responsive_during_segmentation(slow_client):
    """While a slow segment runs, /api/plugins should still return promptly."""
    # Spin up the session.
    home = slow_client.get("/")
    assert home.status_code == 200
    cookie = slow_client.cookies.get("OCDSESSION")

    # Async client lets us issue concurrent requests via httpx.
    import httpx
    base = "http://testserver"
    async def _runner():
        transport = httpx.ASGITransport(app=slow_client.app)
        async with httpx.AsyncClient(transport=transport, base_url=base) as ac:
            ac.cookies.set("OCDSESSION", cookie)
            t0 = time.perf_counter()
            seg_task = asyncio.create_task(
                ac.post("/api/segment", json={"sessionId": cookie})
            )
            # Give the segmentation a moment to start.
            await asyncio.sleep(0.05)
            t_concurrent_start = time.perf_counter()
            list_resp = await ac.get("/api/plugins")
            t_concurrent_done = time.perf_counter()
            seg_resp = await seg_task
            return {
                "list_status": list_resp.status_code,
                "concurrent_latency": t_concurrent_done - t_concurrent_start,
                "total": time.perf_counter() - t0,
                "seg_status": seg_resp.status_code,
            }

    # Newer starlette TestClient uses anyio under the hood, which leaves a
    # running event loop on the calling thread by the time the fixture
    # yields. ``asyncio.run`` refuses to nest. Allow nesting.
    nest_asyncio = pytest.importorskip("nest_asyncio")
    nest_asyncio.apply()
    result = asyncio.run(_runner())
    assert result["list_status"] == 200
    assert result["seg_status"] == 200
    # The concurrent /api/plugins call should not have waited for the slow
    # segmentation. With to_thread it returns in ~ms; without it would
    # block for 0.5s. Allow a 100ms safety margin.
    assert result["concurrent_latency"] < 0.1, (
        f"Concurrent request blocked for {result['concurrent_latency']:.3f}s; "
        "asyncio.to_thread offload may not be working."
    )


# ----- volumes ------------------------------------------------------------

SHAPE = (6, 16, 20)
RAY = {"ro": [0, 0, 5], "rd": [0, 0, -1], "boxMin": [-1, -1, -1], "boxMax": [1, 1, 1]}


@pytest.fixture
def volume(tmp_path):
    """A page with a small volume and its mask: (client, session id)."""
    tifffile = pytest.importorskip("tifffile")
    mask = np.zeros(SHAPE, np.uint8)
    mask[1:5, 4:12, 6:14] = 1
    tifffile.imwrite(tmp_path / "vol.tif", np.random.default_rng(0).integers(0, 255, SHAPE, np.uint8))
    tifffile.imwrite(tmp_path / "vol_masks.tif", mask)
    client = TestClient(create_app())
    client.get("/")
    sid = client.cookies.get("OCDSESSION")
    reply = client.post("/api/open_image", json={"sessionId": sid, "path": str(tmp_path / "vol.tif")})
    assert reply.json()["config"]["hasVolumeMask"]
    return client, sid


class _Gate:
    """Makes a method of the session manager slow: it goes on once the test has opened
    the gate, or after 3 s."""

    def __init__(self, monkeypatch, method):
        self.reached, self.open, self.too_late = threading.Event(), threading.Event(), False
        self.calls, real = 0, getattr(SESSION_MANAGER, method)

        def slow(*args, **kwargs):
            self.calls += 1
            self.reached.set()
            self.too_late |= not self.open.wait(3)
            return real(*args, **kwargs)
        monkeypatch.setattr(SESSION_MANAGER, method, slow)


def _with_requests(client, work):
    """Run ``work(send)`` in an event loop, where ``send`` starts a request to the app."""
    import httpx

    async def run():
        transport = httpx.ASGITransport(app=client.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30) as page:
            return await work(lambda *args, **kwargs: asyncio.create_task(page.request(*args, **kwargs)))

    with ThreadPoolExecutor(1) as pool:                 # (a thread without a loop of its own)
        return pool.submit(asyncio.run, run()).result(60)


def _answers_meanwhile(client, gate, slow, url):
    """Whether *url* is answered while the request *slow* is held at *gate*."""
    async def work(send):
        held = send(*slow[0], **slow[1])
        while not gate.reached.is_set():
            await asyncio.sleep(0.001)
        reply = await send("GET", url)
        meanwhile = not gate.too_late
        gate.open.set()
        assert (await held).status_code == reply.status_code == 200
        return meanwhile

    return _with_requests(client, work)


@pytest.mark.parametrize("method, route, body", [
    ("paint_sphere", "paint_sphere/{}?z=2&group=2&radius=2", {"content": bytes(SHAPE[1] * SHAPE[2])}),
    ("paint_balls", "paint_balls/{}?group=2&radius=2", {"json": {"centers": [[3, 3, 2]]}}),
    ("fill_ray", "fill_ray/{}?group=3", {"json": RAY}),
    ("pick_ray", "pick_ray/{}", {"json": RAY}),
    ("set_mask_slice", "mask_slice/{}?z=2", {"content": bytes(4 * SHAPE[1] * SHAPE[2])}),
])
def test_other_requests_are_answered_during_an_edit(volume, monkeypatch, method, route, body):
    client, sid = volume
    gate = _Gate(monkeypatch, method)
    assert _answers_meanwhile(client, gate, (("POST", "/api/" + route.format(sid)), body), "/api/plugins")


def test_other_requests_are_answered_while_a_new_tab_reads_its_image(volume, tmp_path, monkeypatch):
    client, sid = volume
    monkeypatch.setenv("OCDKIT_VIEWER_SAMPLE_IMAGE", str(tmp_path / "vol.tif"))
    gate = _Gate(monkeypatch, "_load_image_from_path")
    assert _answers_meanwhile(client, gate, (("GET", "/"), {}), f"/api/image/{sid}")


def test_two_requests_with_the_same_cookie_read_the_image_once(volume, monkeypatch):
    """After a restart of the server, a page that asks for two things at once. Other pages
    do not wait for them."""
    client, sid = volume
    other = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER._sessions.pop(sid)
    gate = _Gate(monkeypatch, "_load_image_from_path")
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(SESSION_MANAGER.get_or_create, sid)
        assert gate.reached.wait(10)
        second = pool.submit(SESSION_MANAGER.get_or_create, sid)
        time.sleep(0.05)
        assert SESSION_MANAGER.get(other.session_id) is other and not gate.too_late
        gate.open.set()
        assert first.result(10) is second.result(10) is SESSION_MANAGER.get(sid)
    assert gate.calls == 1 and first.result().current_path.name == "vol.tif"


def test_edits_that_arrive_together_run_in_order(volume, tmp_path, monkeypatch):
    """The page does not wait for a stroke before it sends the undo of it."""
    client, sid = volume
    state = SESSION_MANAGER.get(sid)
    yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]]

    def stroke(x, label):
        disk = (yy - 8) ** 2 + (xx - x) ** 2 < 16
        return f"paint_sphere/{sid}?z=2&radius=2&label={label}", disk.astype(np.uint8).tobytes()

    undo, redo = (f"undo/{sid}", b""), (f"redo/{sid}", b"")
    steps = [stroke(4, 5), undo, stroke(6, 6), stroke(8, 7), undo, undo, redo, stroke(10, 8), undo,
             stroke(12, 0), stroke(14, 9), undo]

    def outcome(replies):
        return [r.json() for r in replies], state.current_mask_volume.tolist(), state.label_group

    in_order = outcome([client.post("/api/" + route, content=body) for route, body in steps])
    client.post("/api/open_mask", json={"sessionId": sid, "path": str(tmp_path / "vol_masks.tif")})
    gate = _Gate(monkeypatch, "_record_edit")           # the first one is held, and the others wait for it

    async def work(send):
        sent = []
        for route, body in steps:
            sent.append(send("POST", "/api/" + route, content=body))
            while len(state.lock._line) < len(sent):
                await asyncio.sleep(0.001)
        gate.open.set()
        return [await reply for reply in sent]

    assert outcome(_with_requests(client, work)) == in_order
    assert not gate.too_late
