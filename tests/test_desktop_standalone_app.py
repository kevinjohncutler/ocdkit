"""The wrapper app that ocdkit makes in ~/Applications must not touch a real application of the same name."""
import os

import pytest

from ocdkit.desktop import pinning

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the launcher is a shell script")


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("__CFBundleIdentifier", raising=False)
    monkeypatch.setattr(pinning, "SYSTEM", "Darwin")
    monkeypatch.setattr(pinning, "_resolve_gui_exe", lambda name: "/somewhere/bin/thing-gui")
    monkeypatch.setattr(pinning, "_create_macos_icns", lambda dest, src: open(dest, "wb").close() or True)
    monkeypatch.setattr(pinning.subprocess, "run", lambda *a, **k: None)
    png = tmp_path / "icon.png"
    png.write_bytes(b"png")
    return pinning.AppIdentity(name="Thing", gui_entry_point="thing-gui", windows_app_id="T", linux_app_id="t",
                               macos_bundle_id="com.thing", icon_png=str(png))


def test_standalone_app_is_left_alone(app, tmp_path, monkeypatch):
    launcher = tmp_path / "Applications/Thing.app/Contents/MacOS/Thing"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"\xcf\xfa\xed\xfe binary")
    ran = []
    monkeypatch.setattr(pinning.os, "execvp", lambda *a: ran.append(a))
    pinning._create_macos_app_bundle(app)
    pinning.relaunch_via_bundle(app)
    assert launcher.read_bytes() == b"\xcf\xfa\xed\xfe binary"
    assert os.listdir(tmp_path / "Applications/Thing.app/Contents") == ["MacOS"]
    assert not ran   # the pip install keeps running itself instead of opening the other program


def test_wrapper_is_made_and_used(app, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(pinning.os, "execvp", lambda *a: ran.append(a))
    pinning._create_macos_app_bundle(app)
    launcher = tmp_path / "Applications/Thing.app/Contents/MacOS/Thing"
    assert launcher.read_text().startswith("#!/bin/bash") and "/somewhere/bin/thing-gui" in launcher.read_text()
    pinning.relaunch_via_bundle(app)
    assert len(ran) == 1


def test_wrapper_with_an_empty_launcher_is_repaired(app, tmp_path):
    launcher = tmp_path / "Applications/Thing.app/Contents/MacOS/Thing"
    launcher.parent.mkdir(parents=True)
    launcher.write_bytes(b"")
    pinning._create_macos_app_bundle(app)
    assert "/somewhere/bin/thing-gui" in launcher.read_text()
