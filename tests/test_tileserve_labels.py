"""A layer can have any name, however the page reaches the tile server."""
import asyncio
import re
import threading
import urllib.request
from urllib.parse import quote, urlsplit

import numpy as np
import pytest

pytest.importorskip("uvicorn")

from ocdkit.tileserve import bridge, server  # noqa: E402
from ocdkit.tileserve.viewer import grid_html  # noqa: E402

LABELS = ["DAPI", "R1 488", "µm", "R1#2", "a?b", "CD3/CD4", "50%"]


@pytest.fixture(scope="module")
def base():
    return server.ensure_server()


@pytest.fixture(scope="module")
def sid(base):
    """A source with one flat layer per name, filled with the position of the name."""
    sid = server.register_pending(3, 2, LABELS)
    for i, label in enumerate(LABELS):
        server.fill(sid, label, np.full((2, 3), i, np.float32), {"mode": "intensity", "lo": 0.0, "hi": 9.0})
        server.attach(sid, label, label.encode())
    yield sid
    server.drop(sid)


@pytest.fixture(scope="module")
def jupyter_base(base):
    """The address of the tile server behind the proxy that Jupyter serves."""
    pytest.importorskip("jupyter_server")
    import tornado.httpserver
    import tornado.netutil
    import tornado.web
    from ocdkit.tileserve import jupyter_ext

    class Proxy(jupyter_ext.TileProxyHandler):
        def prepare(self):              # the login needs a whole Jupyter server
            self.current_user = "someone"

    port = str(urlsplit(base).port)
    allowed, jupyter_ext._ALLOWED_PORTS = jupyter_ext._ALLOWED_PORTS, {port}
    loop, address = asyncio.new_event_loop(), []
    listening = threading.Event()

    def run():
        asyncio.set_event_loop(loop)

        async def listen():
            sockets = tornado.netutil.bind_sockets(0, "127.0.0.1")
            app = tornado.web.Application([(r"/user/a/ocdkit-tiles/(\d+)/(.*)", Proxy)])
            tornado.httpserver.HTTPServer(app).add_sockets(sockets)
            address.append(sockets[0].getsockname()[1])
            listening.set()

        loop.run_until_complete(listen())
        loop.run_forever()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert listening.wait(10)
    yield f"http://127.0.0.1:{address[0]}/user/a/ocdkit-tiles/{port}"
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()
    jupyter_ext._ALLOWED_PORTS = allowed


def address_part(name):
    return quote(name, safe="!~*'()")           # what encodeURIComponent gives


def http_get(url):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {}, b""


@pytest.fixture(params=["direct", "jupyter", "kernel channel"])
def get(request, base):
    if request.param == "kernel channel":
        return lambda path: bridge.handle_request(base, path)
    root = base if request.param == "direct" else request.getfixturevalue("jupyter_base")
    return lambda path: http_get(root + path)


@pytest.mark.parametrize("label", LABELS)
def test_tile_of_any_layer_name(get, sid, label):
    status, headers, body = get(f"/tile/{sid}/{address_part(label)}/0?fmt=raw")
    assert status == 200 and headers["x-dtype"] == "float16"
    np.testing.assert_array_equal(np.frombuffer(body, "<f2"), LABELS.index(label))


@pytest.mark.parametrize("label", LABELS)
def test_attachment_of_any_name(get, sid, label):
    status, _, body = get(f"/attach/{sid}/{address_part(label)}")
    assert status == 200 and body == label.encode()


def test_page_writes_names_in_one_encoded_form():
    page = grid_html("0123456789ab")
    assert re.findall(r"'tile/'\+.*", page) == [
        "'tile/'+SID+'/'+encodeURIComponent(label)+'/'+level+'?fmt=raw'+(query||'');"]
    assert re.findall(r"'attach/'\+SID\+'/'\+(\w+[.(].*?)\);", page) == ["encodeURIComponent(g.attach)"]
