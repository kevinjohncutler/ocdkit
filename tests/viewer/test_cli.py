"""The viewer's command line: what each command starts, and who can reach it."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from ocdkit.viewer import app as viewer_app  # noqa: E402
from ocdkit.viewer import cli  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402


@pytest.fixture(autouse=True)
def _keep_state(monkeypatch):
    monkeypatch.setenv("OCDKIT_VIEWER_ALLOWED_HOSTS", "testserver")
    yield
    ACTIVE_PLUGIN.select(None)
    REGISTRY.clear()


@pytest.fixture
def started(monkeypatch):
    """The launcher that a command calls, with its arguments, instead of a server."""
    calls = []
    for name in ("run_server", "run_desktop"):
        monkeypatch.setattr(viewer_app, name, lambda _name=name, **kw: calls.append((_name, kw)))
    return calls


@pytest.mark.parametrize("argv, host", [
    ([], "127.0.0.1"),
    (["serve"], "127.0.0.1"),
    (["serve", "--https-dev"], "127.0.0.1"),
    (["serve", "--host", "0.0.0.0"], "0.0.0.0"),
    (["serve", "--https-auto"], "0.0.0.0"),                   # made for other devices
    (["serve", "--https-auto", "a.example,b.example"], "0.0.0.0"),
    (["serve", "--https-auto", "--host", "127.0.0.1"], "127.0.0.1"),
])
def test_serve_listens_on_this_computer_unless_asked(started, argv, host):
    cli.main(argv)
    (name, options), = started
    assert name == "run_server"
    assert options["host"] == host


@pytest.mark.parametrize("host, who", [
    ("127.0.0.1", "Only this computer"), ("localhost", "Only this computer"),
    ("::1", "Only this computer"), ("0.0.0.0", "Anyone on your network"),
    ("192.168.1.20", "Anyone on your network"),
])
def test_server_says_who_can_reach_it(monkeypatch, capsys, host, who):
    import uvicorn
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    viewer_app.run_server(host=host)
    line, = [l for l in capsys.readouterr().out.splitlines() if "no login" in l]
    assert who in line
