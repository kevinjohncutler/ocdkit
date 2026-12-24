"""Shared fixtures for end-to-end browser tests.

Spins up a real uvicorn server in a background thread for the duration of the
test session, then yields a Playwright browser/page that's already pointed at
it. Use ``pytest -m e2e tests/e2e`` to run.

Tests that don't actually need the browser (purely server-side) should live
under ``tests/viewer/`` — this directory is for cases where we need to drive
the JS frontend.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from contextlib import closing, contextmanager

import pytest

pytest.importorskip("playwright")
pytest.importorskip("uvicorn")

from playwright.sync_api import sync_playwright  # noqa: E402

from ocdkit.viewer.app import _autoload_plugins, create_app  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER  # noqa: E402


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_port(host: str, port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with closing(socket.create_connection((host, port), timeout=0.5)):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"server at {host}:{port} did not become ready within {timeout}s")


# ---------------------------------------------------------------------------
# Server fixture (session-scoped — one server for the whole test session)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def viewer_server():
    import uvicorn

    REGISTRY.clear()
    _autoload_plugins()  # registers `threshold`
    ACTIVE_PLUGIN.select("threshold")

    port = _free_port()
    config = uvicorn.Config(
        create_app(), host="127.0.0.1", port=port, log_level="warning",
        timeout_keep_alive=600,      # (else a request on a connection that it is closing fails)
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="ViewerE2E", daemon=True)
    thread.start()
    _wait_for_port("127.0.0.1", port, timeout=10.0)

    yield {"host": "127.0.0.1", "port": port, "url": f"http://127.0.0.1:{port}"}

    server.should_exit = True
    thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Per-test reset of mutable singletons so tests are independent
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_active_plugin():
    ACTIVE_PLUGIN.reset_cache()
    yield
    ACTIVE_PLUGIN.reset_cache()


# ---------------------------------------------------------------------------
# Playwright fixtures
# ---------------------------------------------------------------------------


# Package-scoped, NOT session-scoped: an open sync_playwright() keeps its event
# loop registered as running on the main thread, so any later test that starts
# its own sync_playwright() (e.g. tests/test_volume_page.py) would fail with
# "using Playwright Sync API inside the asyncio loop". Closing it when the e2e
# package finishes releases the loop.
@pytest.fixture(scope="package")
def playwright_instance():
    with sync_playwright() as pw:
        yield pw


@pytest.fixture(scope="package")
def browser(playwright_instance):
    # Headless Chromium covers ~99% of GUI behavior; webview-specific quirks
    # are tested separately in tests/e2e/test_pywebview_snapshot.py.
    browser = playwright_instance.chromium.launch(headless=True)
    yield browser
    browser.close()


@contextmanager
def _gpu_chrome(playwright):
    """The installed Google Chrome, for what needs WebGPU: the bundled Chromium has none.
    Chrome is asked for a graphics device once, at the start: when a page ends the graphics
    process later on, the tests after it have to fail, and not to be skipped."""
    # (a build machine without them must not pass quietly)
    missing = pytest.fail if os.environ.get("CI") else pytest.skip
    args = ["--headless=new", "--enable-unsafe-webgpu"]
    if sys.platform == "linux":
        # Headless Chrome draws its pages in software on Linux, and WebGPU can compute there but
        # not draw on a page, unless both use the software Vulkan that Chrome brings along.
        args += ["--enable-features=Vulkan", "--use-vulkan=swiftshader", "--use-angle=swiftshader"]
    try:
        browser = playwright.chromium.launch(channel="chrome", headless=True, args=args)
    except Exception as exc:  # Chrome not installed
        missing(f"Google Chrome unavailable: {exc}")
    try:
        page = browser.new_page()
        page.route("**/*", lambda route: route.fulfill(content_type="text/html", body=""))
        page.goto("http://localhost/")                  # WebGPU needs a page with an address
        if not page.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
            missing("no WebGPU adapter")
        page.close()
        yield browser
    finally:
        browser.close()


@pytest.fixture(scope="package")
def gpu_browser(playwright_instance):
    """One Google Chrome with WebGPU for all tests."""
    with _gpu_chrome(playwright_instance) as browser:
        yield browser


@pytest.fixture
def own_gpu_browser(playwright_instance):
    """The same for one test only, which may end its graphics process."""
    with _gpu_chrome(playwright_instance) as browser:
        yield browser


@pytest.fixture
def page(browser, viewer_server):
    """A fresh page (and context) per test, pointed at the running viewer."""
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    pg = context.new_page()
    # Surface JS errors as test failures rather than silent fails.
    pg.on("pageerror", lambda exc: pytest.fail(f"JS pageerror: {exc}"))
    pg.on(
        "console",
        lambda msg: print(f"[browser console:{msg.type}] {msg.text}")
        if msg.type in ("error", "warning")
        else None,
    )
    pg.goto(viewer_server["url"])
    pg.wait_for_load_state("networkidle", timeout=10000)
    yield pg
    context.close()
