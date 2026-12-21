"""Kernel-channel tile transport (ocdkit.tileserve.bridge), Python side.

The page side (tileserve.transport.TRANSPORT_JS) is exercised end to end in
real VS Code, local and over Remote-SSH, by a separate VS Code test harness.
"""
import types

import pytest

from ocdkit.tileserve import bridge


@pytest.mark.parametrize("env, agent, expected", [
    (None, None, "http"),
    # opt-in only: a VS Code remote server alone no longer selects it
    (None, "/home/u/.vscode-server", "http"),
    ("auto", "/home/u/.vscode-server", "http"),
    ("http", "/home/u/.vscode-server", "http"),
    ("comm", None, "comm"),
    (" COMM ", None, "comm"),
])
def test_transport_mode(monkeypatch, env, agent, expected):
    for k, v in ((bridge.ENV, env), ("VSCODE_AGENT_FOLDER", agent)):
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)
    assert bridge.transport_mode() == expected


@pytest.fixture(scope="module")
def base():
    from ocdkit.tileserve.server import ensure_server
    return ensure_server()


def test_handle_request_serves_own_server(base):
    import numpy as np
    from ocdkit.tileserve.server import attach, register_pending
    sid = register_pending(1, 1, ["_x"])
    attach(sid, "blob0", b"hello-bytes", media="application/octet-stream")
    status, headers, body = bridge.handle_request(base, f"/attach/{sid}/blob0")
    assert status == 200 and body == b"hello-bytes"
    assert headers["content-type"].startswith("application/octet-stream")
    assert "content-length" not in headers            # hop-by-hop stripped
    status, _, _ = bridge.handle_request(base, f"/attach/{sid}/missing")
    assert status in (204, 404)                       # not attached (yet)
    np.testing.assert_equal(bridge.handle_request(base, f"/attach/{sid}/blob0")[2], b"hello-bytes")


@pytest.mark.parametrize("path", ["http://evil.example/", "//evil.example/x", "attach/x", None, 5])
def test_handle_request_rejects_foreign_paths(base, path):
    status, _, body = bridge.handle_request(base, path)
    assert status == 400 and body == b"bad path"


def test_handle_request_reports_dead_server():
    status, _, body = bridge.handle_request("http://127.0.0.1:9", "/info/x")
    assert status == 502 and b"unreachable" in body


class _FakeKernel:
    def __init__(self):
        self.msg_id = "cell-1"

    def get_parent(self, channel="shell"):
        return {"header": {"msg_id": self.msg_id}}


def _fake_shell():
    from IPython.core.formatters import DisplayFormatter
    return types.SimpleNamespace(display_formatter=DisplayFormatter(), kernel=_FakeKernel())


def test_install_noop_in_http_mode(monkeypatch):
    monkeypatch.setenv(bridge.ENV, "http")
    shell = _fake_shell()
    orig = shell.display_formatter.format
    assert bridge.install("http://127.0.0.1:8137", shell=shell) is False
    assert shell.display_formatter.format == orig


def test_install_noop_outside_a_kernel(monkeypatch):
    monkeypatch.setenv(bridge.ENV, "comm")
    from IPython.core.formatters import DisplayFormatter
    shell = types.SimpleNamespace(display_formatter=DisplayFormatter(), kernel=None)
    assert bridge.install("http://127.0.0.1:8137", shell=shell) is False


def test_formatter_hook_marks_tile_outputs(monkeypatch):
    pytest.importorskip("anywidget")
    from IPython.display import HTML
    monkeypatch.setenv(bridge.ENV, "comm")
    shown = []
    import IPython.display
    monkeypatch.setattr(IPython.display, "display", lambda obj, **kw: shown.append(obj))
    base = "http://127.0.0.1:8137"
    shell = _fake_shell()
    try:
        assert bridge.install(base, shell=shell) is True
        assert bridge.install(base, shell=shell) is True          # idempotent
        token = shell.display_formatter._ocd_tile_transport["token"]

        data, _ = shell.display_formatter.format(HTML("<p>no tiles here</p>"))
        assert data["text/html"] == "<p>no tiles here</p>" and not shown

        fig = HTML(f'<img src="{base}/attach/abc/hires0">')
        data, _ = shell.display_formatter.format(fig)
        assert data["text/html"].startswith("<script>")
        assert f'expect("{base}","{token}")' in data["text/html"]
        assert data["text/html"].endswith(f'<img src="{base}/attach/abc/hires0">')
        assert len(shown) == 1                                     # bridge shown with the figure

        shell.display_formatter.format(fig)                        # same cell: no second bridge
        assert len(shown) == 1
        shell.kernel.msg_id = "cell-2"
        shell.display_formatter.format(fig)                        # next cell: bridge again
        assert len(shown) == 2

        assert shell.display_formatter.format(shown[0])[0].get("text/html") is None or \
            base not in shell.display_formatter.format(shown[0])[0].get("text/html", "")
    finally:
        bridge.uninstall(shell=shell)
    data, _ = shell.display_formatter.format(fig)
    assert data["text/html"] == f'<img src="{base}/attach/abc/hires0">'   # uninstall restores


def test_transport_js_is_one_expression():
    js = bridge.TRANSPORT_JS
    assert js.startswith("(function (root)") and js.rstrip().endswith("})(window);")
    assert "__ocdTransport" in bridge._BRIDGE_ESM and "export default" in bridge._BRIDGE_ESM


def test_hello_blanks_shown_bridge_outputs(monkeypatch):
    """Once the frontend holds the bridge model, its outputs are blanked so a
    saved notebook has no widget output to error on when reopened."""
    pytest.importorskip("anywidget")
    monkeypatch.setenv(bridge.ENV, "comm")
    b = bridge._make_bridge("http://127.0.0.1:8137")
    updates = []
    handle = types.SimpleNamespace(update=lambda obj: updates.append(obj))
    b._shown.append(handle)
    b._on_msg(b, {"hello": 1}, [])
    assert len(updates) == 1 and updates[0]._repr_mimebundle_() == {"text/plain": ""}
    assert b._shown == []
    b._on_msg(b, {"hello": 1}, [])          # nothing left to blank
    assert len(updates) == 1
    b.close()
