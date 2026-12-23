"""Quitting the Mac app ends the process inside Cocoa, so the server is stopped before."""

from __future__ import annotations

import sys

import pytest

from ocdkit.viewer import mac_chrome


@pytest.mark.skipif(sys.platform != "darwin", reason="Cocoa only")
def test_quit_calls_back():
    center = pytest.importorskip("AppKit").NSNotificationCenter.defaultCenter()
    calls = []
    mac_chrome.on_quit(lambda: calls.append("quit"))
    assert not calls
    center.postNotificationName_object_("NSApplicationWillTerminateNotification", None)
    assert calls == ["quit"]


def test_other_systems_need_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "AppKit", None)
    mac_chrome.on_quit(lambda: None)
