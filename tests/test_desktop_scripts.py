"""Scripts that the desktop helpers run or write work for any folder name."""

from __future__ import annotations

import base64
import os
import subprocess
import sys

import pytest

from ocdkit.desktop import pinning

FOLDER = "scans\\\" $(echo INJECTED) `echo INJECTED` 'x'"
APP = pinning.AppIdentity(
    name="test-app", gui_entry_point="test-app-gui", windows_app_id="Test.App",
    linux_app_id="test-app", macos_bundle_id="com.test.app", description=FOLDER,
    categories="Science;", icon_png=None)


@pytest.mark.parametrize("system, shell", [("Darwin", ""), ("Windows", "cmd"), ("Windows", "pwsh")])
def test_terminal_folder_is_not_part_of_a_script(monkeypatch, system, shell):
    calls = []
    monkeypatch.setattr(pinning, "SYSTEM", system)
    monkeypatch.setattr(pinning, "shell_executable", lambda: shell)
    monkeypatch.setattr(pinning.subprocess, "Popen", lambda command, **kw: calls.append((command, kw)))
    pinning.open_in_terminal("run-it", FOLDER)
    (command, options), = calls
    if system == "Darwin":
        script, line = command[command.index("-e") + 1:]
        assert line == f"cd {pinning._sh_quote(FOLDER)} && run-it"
    elif shell == "cmd":
        script = command
        assert options["cwd"] == FOLDER and "run-it" in script
    else:
        script = base64.b64decode(command.split()[-1]).decode("utf-16-le")
        assert FOLDER in options["env"].values() and "run-it" in script
    assert "scans" not in script


@pytest.mark.skipif(sys.platform != "darwin", reason="needs osascript")
def test_macos_accepts_the_terminal_script(monkeypatch, tmp_path):
    calls = []
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", lambda command, **kw: calls.append(command))
        pinning.open_in_terminal("ls", str(tmp_path))
    script = calls[0][calls[0].index("-e") + 1]
    r = subprocess.run(["osacompile", "-o", str(tmp_path / "terminal.scpt"), "-e", script],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


def test_start_menu_shortcut_paths_are_not_part_of_a_script(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("APPDATA", str(tmp_path / FOLDER))
    monkeypatch.setitem(sys.modules, "win32com", None)         # the case without pywin32
    monkeypatch.setattr(pinning, "_resolve_gui_exe", lambda name: str(tmp_path / FOLDER / "app.exe"))
    monkeypatch.setattr(pinning.subprocess, "run", lambda command, **kw: calls.append((command, kw)))
    pinning._create_windows_shortcut(APP)
    (command, options), = calls
    assert not any("scans" in part or "app.exe" in part for part in command)
    values = [v for name, v in options["env"].items() if name.startswith("OCDKIT_")]
    assert {str(tmp_path / FOLDER / "app.exe"), APP.description} <= set(values)
    assert all(f"$env:{name}" in command[-1] for name in options["env"] if name.startswith("OCDKIT_SHORTCUT"))


@pytest.mark.skipif(os.name == "nt", reason="the launcher is a shell script")
def test_mac_launcher_starts_an_app_in_any_folder(monkeypatch, tmp_path):
    app = tmp_path / FOLDER / "app"
    app.parent.mkdir()
    app.write_text('#!/bin/sh\necho started "$@"\n', encoding="utf-8")
    app.chmod(0o755)
    run = subprocess.run
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pinning, "SYSTEM", "Darwin")
    monkeypatch.setattr(pinning, "_resolve_gui_exe", lambda name: str(app))
    monkeypatch.setattr(pinning, "_resolve_source_png", lambda app: __file__)
    monkeypatch.setattr(pinning, "_create_macos_icns", lambda *args: None)
    monkeypatch.setattr(pinning.subprocess, "run", lambda *args, **kw: None)
    pinning._create_macos_app_bundle(APP)
    launcher = tmp_path / "Applications" / "test-app.app" / "Contents" / "MacOS" / "test-app"
    r = run([str(launcher), "serve"], capture_output=True, text=True, timeout=30)
    assert r.stdout == "started serve\n", r.stderr
