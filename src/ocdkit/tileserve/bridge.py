"""Serve the tile server over the kernel connection when the page can't reach it.

Figures fetch their pixels from the in-kernel tile server at
``http://127.0.0.1:<port>``. That works when the browser runs on the same
machine as the kernel (local VS Code, local JupyterLab) or reaches it through
the Jupyter proxy (``jupyter_ext``). It cannot work when **VS Code's remote
server** runs the kernel (Remote-SSH, Tunnels, WSL, Dev Containers,
Codespaces): the output webview is on the user's machine, so its 127.0.0.1 is
not the kernel's, and there is no Jupyter server to proxy through.

The fix is to use the one channel every frontend already has to the kernel:
a Jupyter widget comm. :class:`TileBridge` is a hidden anywidget; the page-side
router (:mod:`.transport`) sends ``{id, path}`` for any request to the kernel's
tile origin, the bridge performs that GET against its own server (same host,
so loopback works) and replies with status, headers and the body as a binary
buffer. Figure code is unchanged: its URLs stay the kernel's URLs.

This is OPT-IN and not the recommended Remote-SSH setup: measured in VS Code
(2026-11-06) it is ~50x slower than direct HTTP on large payloads (8 MB: ~830
vs ~15 ms), waits for the kernel to go idle, and dropped a reply in a 64-request
burst. Remote kernels in VS Code get their tile port forwarded by the ocdkit
VS Code extension instead (``tileserve.vscode``).

Activation (``OCDKIT_TILESERVE_TRANSPORT``):

* ``auto`` / unset (default): ``http``.
* ``comm``: route over the kernel channel.
* ``http``: never.

In ``comm`` mode :func:`install` wraps IPython's display formatter: any HTML
output that references the tile server gets the router bootstrap prepended,
and the bridge widget is displayed once per cell execution so a live channel
sits next to the figure. Nothing changes in ``http`` mode.

Limitation: widget messages are handled by the kernel's main thread, so a
figure's tiles stream while the kernel is idle (or between cells), not during
a long-running cell. The HTTP path has no such limit.
"""
from __future__ import annotations

import http.client
import json
import os
import secrets
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

from .transport import TRANSPORT_JS

ENV = "OCDKIT_TILESERVE_TRANSPORT"
_HOP_BY_HOP = {"connection", "keep-alive", "transfer-encoding", "te", "trailer",
               "upgrade", "proxy-authenticate", "proxy-authorization", "content-length"}

_BRIDGE_ESM = TRANSPORT_JS + r"""

function connect(model) {
  var T = window.__ocdTransport;
  var origin = model.get('origin'), token = model.get('token');
  var key = '__ocdBridge_' + token;
  if (window[key]) return;
  window[key] = true;
  T.install(window);
  var seq = 0, pending = new Map();
  model.on('msg:custom', function (msg, buffers) {
    var done = pending.get(msg.id);
    if (!done) return;
    pending.delete(msg.id);
    var b = buffers && buffers[0], body;
    if (!b) body = new ArrayBuffer(0);
    else if (b instanceof ArrayBuffer) body = b;
    else body = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
    done({ status: msg.status, headers: msg.headers || {}, body: body });
  });
  T.register(origin, token, function (path) {
    return new Promise(function (resolve) {
      var id = ++seq;
      pending.set(id, resolve);
      model.send({ id: id, path: path });
    });
  });
}

export default {
  initialize({ model }) { connect(model); },
  render({ model, el }) {
    connect(model);
    el.style.cssText = 'display:none';
    // Tell the kernel this frontend now holds the bridge model: it then blanks
    // this output (the connection lives on in the model), so a SAVED notebook
    // carries no widget output to show an error for when reopened later.
    model.send({ hello: 1 });
  },
};
"""


def transport_mode() -> str:
    """``'comm'`` or ``'http'`` for this kernel (see module docstring)."""
    v = os.environ.get(ENV, "auto").strip().lower()
    if v in ("comm", "http"):
        return v
    # Opt-in only: the kernel channel is ~50x slower on large payloads and stalls
    # while the kernel is busy (measured 2026-11-06), so Remote-SSH uses a port
    # forward instead (the ocdkit VS Code extension, ``tileserve.vscode``).
    return "http"


def _local_get(base: str, path: str, _tls=threading.local()):
    """GET ``path`` from our own tile server, one keep-alive connection per thread."""
    u = urlsplit(base)
    key = (u.hostname, u.port)
    conns = _tls.__dict__.setdefault("conns", {})   # keyed by server: a restart may move the port
    conn = conns.get(key)
    for attempt in (0, 1):
        if conn is None:
            conn = conns[key] = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
        try:
            conn.request("GET", path, headers={"Accept-Encoding": "identity"})
            r = conn.getresponse()
            body = r.read()
            headers = {k.lower(): v for k, v in r.getheaders() if k.lower() not in _HOP_BY_HOP}
            return r.status, headers, body
        except (http.client.HTTPException, OSError):
            try:
                conn.close()
            except Exception:
                pass
            conn = conns[key] = None
            if attempt:
                raise


def handle_request(base: str, path):
    """Serve one routed request: returns ``(status, headers, body)``. Only paths
    on our own tile server are served (never another host)."""
    if not isinstance(path, str) or not path.startswith("/") or path.startswith("//"):
        return 400, {"content-type": "text/plain"}, b"bad path"
    try:
        return _local_get(base, path)
    except Exception as e:  # noqa: BLE001 - reported to the page as a gateway error
        return 502, {"content-type": "text/plain"}, f"tile server unreachable: {e}".encode()


_BRIDGE = None
_BRIDGE_LOCK = threading.Lock()


class _Blank:
    """What a bridge output becomes once the frontend has connected."""

    def _repr_mimebundle_(self, include=None, exclude=None):
        return {"text/plain": ""}


def _make_bridge(base: str):
    import anywidget
    import traitlets

    class TileBridge(anywidget.AnyWidget):
        """Hidden widget carrying tile-server requests over the kernel connection."""
        _esm = _BRIDGE_ESM
        origin = traitlets.Unicode().tag(sync=True)
        token = traitlets.Unicode().tag(sync=True)

        def __init__(self, **kw):
            super().__init__(**kw)
            self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ocdkit-tilebridge")
            self._shown = []   # DisplayHandles of bridge outputs not yet blanked
            self.on_msg(self._on_msg)

        def _on_msg(self, _widget, content, _buffers):
            if not isinstance(content, dict):
                return
            if content.get("hello"):
                self._blank_shown()
                return
            if "id" in content:
                self._pool.submit(self._reply, content["id"], content.get("path"))

        def _blank_shown(self):
            handles, self._shown = self._shown, []
            for h in handles:
                try:
                    h.update(_Blank())
                except Exception:  # noqa: BLE001
                    pass

        def _reply(self, rid, path):
            status, headers, body = handle_request(base, path)
            try:
                self.send({"id": rid, "status": status, "headers": headers}, [body])
            except Exception:  # noqa: BLE001 - comm closed (kernel shutting down)
                pass

    return TileBridge(origin=base, token=secrets.token_hex(8))


def bootstrap_html(base: str, token: str) -> str:
    """Script prepended to a tile-server HTML output in comm mode."""
    return ("<script>" + TRANSPORT_JS + "\nwindow.__ocdTransport.expect("
            + json.dumps(base) + "," + json.dumps(token) + ").install(window);</script>")


def install(base: str, shell=None) -> bool:
    """Enable the comm transport for this kernel if :func:`transport_mode` says
    so. Idempotent; called by ``ensure_server()``. Returns True when active."""
    global _BRIDGE
    if transport_mode() != "comm":
        return False
    try:
        if shell is None:
            from IPython import get_ipython
            shell = get_ipython()
    except Exception:  # noqa: BLE001
        shell = None
    if shell is None or getattr(shell, "kernel", None) is None:
        return False  # not in a Jupyter kernel: nothing renders HTML anyway
    fmt = shell.display_formatter
    with _BRIDGE_LOCK:
        if getattr(fmt, "_ocd_tile_transport", None) is not None:
            return True
        try:
            _BRIDGE = _make_bridge(base)
        except ImportError:
            warnings.warn(
                "ocdkit: this kernel runs under VS Code's remote server, so figures need "
                "the kernel-channel transport, which requires the 'anywidget' package "
                "(pip install anywidget). Falling back to direct loopback URLs, which "
                "only work if the tile-server port is forwarded.", RuntimeWarning)
            return False
        bridge = _BRIDGE
        boot = bootstrap_html(base, bridge.token)
        orig_format = fmt.format
        state = {"parent": None}

        def _parent_id():
            try:
                p = shell.kernel.get_parent()
            except TypeError:
                p = shell.kernel.get_parent("shell")
            except Exception:  # noqa: BLE001
                p = None
            return ((p or {}).get("header") or {}).get("msg_id")

        def format(obj, include=None, exclude=None):
            data, md = orig_format(obj, include=include, exclude=exclude)
            html = data.get("text/html") if isinstance(data, dict) else None
            if obj is bridge or not isinstance(html, str) or base not in html:
                return data, md
            pid = _parent_id()
            if pid is None or pid != state["parent"]:
                state["parent"] = pid
                from IPython.display import display
                # A live channel next to this cell's figures; blanked once the
                # frontend says hello (see TileBridge._blank_shown).
                h = display(bridge, display_id=True)
                if h is not None:
                    bridge._shown.append(h)
            data = dict(data)
            data["text/html"] = boot + html
            return data, md

        fmt.format = format
        fmt._ocd_tile_transport = {"base": base, "token": bridge.token, "orig": orig_format}
    return True


def uninstall(shell=None) -> None:
    """Remove the formatter hook (tests / ``reset_server``)."""
    global _BRIDGE
    try:
        if shell is None:
            from IPython import get_ipython
            shell = get_ipython()
        fmt = shell.display_formatter
        st = getattr(fmt, "_ocd_tile_transport", None)
        if st:
            fmt.format = st["orig"]
            fmt._ocd_tile_transport = None
    except Exception:  # noqa: BLE001
        pass
    b, _BRIDGE = _BRIDGE, None
    if b is not None:
        try:
            b.close()
        except Exception:  # noqa: BLE001
            pass
