"""``--plugin module:attr`` reaches the process that serves the page."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import closing, contextmanager
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer.app import _autoload_plugins, create_app  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.plugins.threshold import plugin as threshold  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src"
MODULE = '''
from ocdkit.viewer import SegmentationPlugin
plugin = SegmentationPlugin(name="not_packaged", version="1", description="", widgets=[],
                            run=lambda image, params: image[..., 0] > 0)
'''


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "plugin_to_try.py").write_text(MODULE, encoding="utf-8")
    return tmp_path


@pytest.fixture
def registry(monkeypatch, folder):
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.setenv("OCDKIT_VIEWER_PLUGINS", "")
    REGISTRY.clear()
    REGISTRY.register(threshold)
    ACTIVE_PLUGIN.select("threshold")
    yield REGISTRY
    ACTIVE_PLUGIN.select(None)
    REGISTRY.clear()
    sys.modules.pop("plugin_to_try", None)


@contextmanager
def running_server(folder, *flags, timeout=90.0):
    """A server started from the command line in ``folder``: its URL and its log file."""
    with closing(socket.socket()) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONUNBUFFERED="1",
               OCDKIT_VIEWER_SESSION_STORE=str(folder / "sessions.json"))
    url, log = f"http://127.0.0.1:{port}", folder / "server.log"
    with open(log, "wb") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "ocdkit.viewer", "serve", "--port", str(port), *flags],
            cwd=folder, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            end = time.time() + timeout
            while True:
                try:
                    urllib.request.urlopen(f"{url}/api/plugins", timeout=10).close()
                    break
                except OSError:
                    if proc.poll() is not None or time.time() > end:
                        raise RuntimeError(log.read_text(errors="replace"))
                    time.sleep(0.1)
            yield url, log
        finally:
            if os.name == "nt":            # the process that --reload starts, too
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            else:
                proc.terminate()
            proc.wait(timeout=20)


def _plugins_of_server(folder, *flags):
    """Names that a server started from the command line lists, and what it printed."""
    with running_server(folder, *flags) as (url, log):
        with urllib.request.urlopen(f"{url}/api/plugins", timeout=10) as r:
            names = [p["name"] for p in json.load(r)["plugins"]]
    return names, log.read_text(errors="replace")


@pytest.mark.parametrize("reload", ["--reload", "--no-reload"])
def test_serve_lists_the_plugin(folder, reload):
    names, _ = _plugins_of_server(folder, reload, "--plugin", "plugin_to_try:plugin")
    assert "not_packaged" in names and "threshold" in names


def test_bad_plugin_is_reported_and_the_server_starts(folder):
    names, output = _plugins_of_server(folder, "--plugin", "no_such_module:plugin",
                                       "--plugin", "plugin_to_try:missing", "--plugin", "plugin_to_try")
    assert "threshold" in names and "not_packaged" not in names
    for spec in ("no_such_module:plugin", "plugin_to_try:missing", "plugin_to_try"):
        assert repr(spec) in output


def test_app_reads_the_plugins_from_the_environment(monkeypatch, registry):
    monkeypatch.setenv("OCDKIT_VIEWER_PLUGINS", "plugin_to_try:plugin")
    with TestClient(create_app()) as client:
        listed = [p["name"] for p in client.get("/api/plugins").json()["plugins"]]
    assert "not_packaged" in listed


def test_a_later_call_without_plugins_keeps_them(registry):
    _autoload_plugins(["plugin_to_try:plugin"])
    registry.clear()
    _autoload_plugins()
    assert "not_packaged" in registry
