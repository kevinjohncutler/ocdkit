"""The viewer has no login, so a website that the user visits must not be able to
use it through their browser."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("fastapi")
imageio = pytest.importorskip("imageio.v2")

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.viewer import app as viewer_app  # noqa: E402
from ocdkit.viewer.app import create_app  # noqa: E402
from ocdkit.viewer.plugins.registry import REGISTRY  # noqa: E402
from ocdkit.viewer.segmentation import ACTIVE_PLUGIN  # noqa: E402

HOME = "http://127.0.0.1:8765"
OTHER = "https://evil.example"
ALLOW_ORIGIN = "access-control-allow-origin"


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    monkeypatch.setenv("OCDKIT_VIEWER_ALLOWED_HOSTS", "")
    monkeypatch.setenv("OCDKIT_VIEWER_ALLOWED_ORIGINS", "")
    monkeypatch.setattr("ocdkit.tls.hostnames._autodetect_names",
                        lambda: ["Bench-Mac", "Bench-Mac.local", "192.168.1.20"])


def _client(base_url: str = HOME) -> TestClient:
    return TestClient(create_app(), base_url=base_url)


@pytest.fixture
def client():
    return _client()


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "scan.png"
    imageio.imwrite(path, np.arange(256, dtype=np.uint8).reshape(16, 16))
    return path


def _session(client) -> str:
    return re.search(r'"sessionId"\s*:\s*"([^"]+)"', client.get("/").text).group(1)


def _open(client, image, **headers):
    return client.post("/api/open_image", headers=headers,
                       json={"sessionId": _session(client), "path": str(image)})


# -- another website -------------------------------------------------------


@pytest.mark.parametrize("headers", [
    {"Origin": OTHER},
    {"Origin": "null"},                                       # a sandboxed frame
    {"Origin": "http://127.0.0.1:9999"},                      # another program on this computer
    {"Origin": OTHER, "Sec-Fetch-Site": "cross-site"},
    {"Origin": "http://localhost:8888", "Sec-Fetch-Site": "same-site"},
    {"Sec-Fetch-Site": "cross-site"},                         # an image tag sends no origin
])
def test_another_website_is_refused(client, image, headers):
    r = _open(client, image, **headers)
    assert r.status_code == 403
    assert ALLOW_ORIGIN not in r.headers
    body = r.json()
    assert body["ok"] is False and "OCDKIT_VIEWER_ALLOWED_ORIGINS" in body["detail"]
    image_url = f"/api/image/{_session(client)}"
    assert client.get(image_url, headers=headers).status_code == 403


def test_another_website_cannot_read_the_page(client):
    r = client.get("/", headers={"Origin": OTHER, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 200                                # a link or a frame may open it
    assert ALLOW_ORIGIN not in r.headers                       # but a script may not read it
    assert "x-frame-options" not in r.headers


def test_preflight_of_another_website_is_refused(client):
    r = client.options("/api/open_image", headers={
        "Origin": OTHER, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert r.status_code == 403
    assert ALLOW_ORIGIN not in r.headers


def test_guard_covers_an_app_below_a_path(image):
    from fastapi import FastAPI
    parent = FastAPI()
    parent.mount("/viewer", create_app())
    client = TestClient(parent, base_url=HOME)
    assert client.get("/viewer/api/plugins").status_code == 200
    assert client.get("/viewer/api/plugins", headers={"Origin": OTHER}).status_code == 403


def test_every_route_with_data_is_below_api():
    """The guard protects /api, so a route elsewhere must not hold data."""
    others = [p for p in create_app().openapi()["paths"] if not p.startswith("/api/")]
    assert [p for p in others if p != "/" and not p.startswith("/trust")] == []


# -- the viewer's own page, scripts, and listed websites -------------------


@pytest.mark.parametrize("headers", [
    {},                                                        # a script
    {"Origin": HOME},
    {"Origin": HOME, "Sec-Fetch-Site": "same-origin"},
    {"Sec-Fetch-Site": "none"},                                # typed into the address bar
    # A proxy that rewrites Host: the browser still knows it is the same origin.
    {"Origin": "https://viewer.example", "Sec-Fetch-Site": "same-origin"},
])
def test_own_page_and_scripts_pass(client, image, headers):
    r = _open(client, image, **headers)
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("fetch_site", [{}, {"Sec-Fetch-Site": "cross-site"}])
def test_listed_website_passes(monkeypatch, image, fetch_site):
    listed = "https://notebooks.example"
    monkeypatch.setenv("OCDKIT_VIEWER_ALLOWED_ORIGINS", f"https://a.example, {listed}/")
    client = _client()
    headers = {"Origin": listed, **fetch_site}
    preflight = client.options("/api/open_image", headers={
        **headers, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert preflight.status_code == 200
    assert preflight.headers[ALLOW_ORIGIN] == listed
    r = _open(client, image, **headers)
    assert r.status_code == 200
    assert r.headers[ALLOW_ORIGIN] == listed
    assert client.get("/", headers=headers).headers[ALLOW_ORIGIN] == listed
    assert _open(client, image, Origin=OTHER, **fetch_site).status_code == 403


def test_plain_assets_stay_readable_from_other_websites(client):
    for path in ("/static/app.js", "/hdr-static/hdr_colormap.js"):
        r = client.get(path, headers={"Origin": OTHER, "Sec-Fetch-Site": "cross-site"})
        assert r.status_code == 200
        assert r.headers.get_list(ALLOW_ORIGIN) == ["*"]
    r = client.get("/trust/_pixel", headers={"Origin": OTHER, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 200
    assert r.headers.get_list(ALLOW_ORIGIN) == ["*"]


# -- the name in the address bar -------------------------------------------


@pytest.mark.parametrize("path", ["/", "/api/plugins", "/static/app.js"])
def test_unknown_host_name_is_refused(path):
    """A website can point its own name at this computer. The browser then treats
    the viewer as a part of that website, and only the Host header tells."""
    r = _client("http://evil.example:8765").get(path, headers={"Sec-Fetch-Site": "same-origin"})
    assert r.status_code == 400
    assert "OCDKIT_VIEWER_ALLOWED_HOSTS" in r.json()["detail"]
    assert "evil.example" in r.json()["detail"]


@pytest.mark.parametrize("host", [
    "localhost", "LOCALHOST:8765", "viewer.localhost:8765", "localhost.:8765",
    "127.0.0.1:8765", "[::1]:8765", "192.168.7.7:8765", "[fd00::7]",
    "bench-mac:8765", "Bench-Mac.local:8765",
])
def test_names_of_this_computer_pass(client, host):
    assert client.get("/api/plugins", headers={"Host": host}).status_code == 200


def test_listed_host_name_passes(monkeypatch):
    monkeypatch.setenv("OCDKIT_VIEWER_ALLOWED_HOSTS", "a.example, Viewer.Example:8080")
    assert _client("http://viewer.example").get("/").status_code == 200
    assert _client("http://b.example").get("/").status_code == 400


@pytest.mark.parametrize("options, name", [
    (dict(host="scope-pc.example"), "scope-pc.example"),
    (dict(host="0.0.0.0", https_auto=["one.example", "two.example"]), "two.example"),
])
def test_name_given_at_the_start_passes(monkeypatch, tmp_path, options, name):
    """Also in the process that ``--reload`` starts, which knows only the environment."""
    import uvicorn
    monkeypatch.setenv("WATCHFILES_FORCE_POLLING", "true")     # run_server sets it for good
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    monkeypatch.setattr("ocdkit.tls.ensure_cert",
                        lambda *a, **k: (str(tmp_path / "c.pem"), str(tmp_path / "c.key")))
    monkeypatch.setattr("ocdkit.viewer.assets.set_trust_probe_origins", lambda origins: None)
    for thread in ("start_trust_setup_sidecar", "start_https_demuxer"):
        monkeypatch.setattr(viewer_app, thread, lambda *a, **k: None)
    try:
        viewer_app.run_server(port=8765, reload=True, **options)
        assert _client(f"http://{name}:8765").get("/api/plugins").status_code == 200
        assert _client("http://evil.example:8765").get("/api/plugins").status_code == 400
    finally:
        ACTIVE_PLUGIN.select(None)
        REGISTRY.clear()
