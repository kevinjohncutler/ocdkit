"""The viewer's command line: what each command starts, and who can reach it."""

from __future__ import annotations

import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from ocdkit.cli.main import main as ocdkit_main  # noqa: E402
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


# -- the app icon, which starts ocdkit-viewer-gui without arguments --------


def test_app_icon_opens_the_window(started):
    cli.gui_main([])
    (name, options), = started
    assert name == "run_desktop"
    assert options["reload"] is False


def test_app_command_still_takes_arguments(started, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["ocdkit-viewer-gui", "serve", "--port", "9000"])
    cli.gui_main()
    cli.gui_main(["desktop"])
    (first, options), (second, _) = started
    assert (first, options["port"], second) == ("run_server", 9000, "run_desktop")


def test_app_without_a_console_can_start_its_server(monkeypatch):
    """Windows gives such an app no output streams, and uvicorn asks them for colors."""
    import uvicorn

    servers = []
    monkeypatch.setattr(viewer_app, "run_desktop",
                        lambda **kw: servers.append(uvicorn.Config(lambda: None)))
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    cli.gui_main([])
    assert len(servers) == 1


def test_icons_start_the_app_command():
    pyproject = Path(__file__).resolve().parents[2].joinpath("pyproject.toml")
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert project["gui-scripts"] == {"ocdkit-viewer-gui": "ocdkit.viewer.cli:gui_main"}


@pytest.mark.parametrize("command", [cli.main, ocdkit_main])
def test_version(command, capsys):
    with pytest.raises(SystemExit) as end:
        command(["--version"])
    assert end.value.code == 0
    assert capsys.readouterr().out.strip() == f"ocdkit {version('ocdkit')}"
