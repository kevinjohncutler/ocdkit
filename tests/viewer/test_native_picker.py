"""The macOS file dialog, the log, and the development key: nothing for others to use."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.tls import paths as tls_paths  # noqa: E402
from ocdkit.viewer import app as viewer_app  # noqa: E402
from ocdkit.viewer import assets, routes  # noqa: E402

SRC = Path(__file__).resolve().parents[2] / "src"
# the end of an AppleScript string, followed by a command of its own
FOLDER = '/Users/x/scans\\" & (do shell script \\"echo INJECTED\\") & \\"'


@pytest.fixture
def dialog(monkeypatch):
    """The command that opens the dialog, instead of the dialog."""
    commands = []

    def run(command, **options):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="/Users/x/chosen\n", stderr="")

    def open_dialog(*args):
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "run", run)
            assert routes._choose_path_osascript(*args) == "/Users/x/chosen"
        return commands[-1]
    return open_dialog


@pytest.mark.parametrize("kind", ["file", "folder"])
def test_folder_is_an_argument_and_not_part_of_the_script(dialog, kind):
    command = dialog(kind, FOLDER)
    assert command.count(FOLDER) == 1
    assert not any("scans" in part for part in command if part != FOLDER)
    assert f"choose {kind}" in " ".join(command)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs osascript")
@pytest.mark.parametrize("args", [("file", FOLDER), ("folder", FOLDER), ("file",), ("folder",)])
def test_macos_accepts_the_script(dialog, tmp_path, args):
    """The script compiles, and what it receives is the folder's name, unchanged."""
    command = dialog(*args)
    script = command[command.index("-e") + 1]
    r = subprocess.run(["osacompile", "-o", str(tmp_path / "dialog.scpt"), "-e", script],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    if FOLDER in args:
        start, end = script.index("choose "), script.index("(POSIX file")
        shown = [part if part != script else script[:start] + script[end:] for part in command]
        r = subprocess.run(shown, capture_output=True, text=True, timeout=30)
        assert r.stdout == FOLDER + "\n", r.stderr


def test_importing_the_viewer_writes_no_log():
    code = '''if True:
        import sys
        written = []
        def watch(event, args):
            if event == "open" and isinstance(args[1], str) and set(args[1]) & set("wax+"):
                written.append(str(args[0]))
        sys.addaudithook(watch)
        import ocdkit.viewer.routes
        print([p for p in written if p.endswith((".txt", ".log"))])
    '''
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, PYTHONPATH=str(SRC)),
                       capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "[]", r.stdout + r.stderr


def test_page_messages_go_to_the_users_log_once(monkeypatch, tmp_path):
    log = tmp_path / "logs" / "viewer.log"
    monkeypatch.setattr(assets, "LOG_DIR", log.parent)
    monkeypatch.setattr(assets, "LOG_FILE", log)
    client = TestClient(viewer_app.create_app())
    assert not log.exists()
    for body in ({"message": "one"}, {"messages": ["two"]}, {"entries": [{"kind": "three"}]}):
        assert client.post("/api/log", json=body).status_code == 200
    lines = log.read_text(encoding="utf-8").splitlines()
    assert [line.split("] ", 1)[1] for line in lines] == ["one", "two", '{"kind": "three"}']


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs openssl")
def test_development_key_is_private_and_renewed(monkeypatch, tmp_path):
    monkeypatch.setattr(tls_paths, "user_config_dir", lambda *a: str(tmp_path / "config"))
    cert, key = viewer_app._ensure_dev_certificate()
    assert tmp_path in Path(key).parents, "in the user's own folder, not in " + tempfile.gettempdir()
    if os.name == "posix":
        assert stat.S_IMODE(Path(key).parent.stat().st_mode) == 0o700
    first = Path(cert).read_bytes()
    assert viewer_app._ensure_dev_certificate() == (cert, key)
    assert Path(cert).read_bytes() == first          # a browser keeps trusting it

    from ocdkit.tls import local_ca

    class NextWeek(local_ca.datetime):
        @classmethod
        def now(cls, tz=None):
            return super().fromtimestamp(time.time() + 6.5 * 86400, tz)
    monkeypatch.setattr(local_ca, "datetime", NextWeek)
    viewer_app._ensure_dev_certificate()
    assert Path(cert).read_bytes() != first          # it is made for seven days
