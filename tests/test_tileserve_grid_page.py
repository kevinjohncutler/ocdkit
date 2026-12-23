"""The viewer page at /grid/{sid}: text from the address never becomes page code."""
import json
import re

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.tileserve import server  # noqa: E402
from ocdkit.tileserve.viewer import grid_html  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(server.make_app()) as c:
        yield c


def page_sid(html):
    """The string the page script gets as its id. Fails when it is not exactly one
    string literal, which is what an id that breaks out of its quotes gives."""
    literal = re.search(r"^const SID=(.*);$", html, re.M).group(1)
    assert "<" not in literal          # "</script>" would end the script element
    return json.loads(literal)


def test_page_of_a_registered_source(client):
    sid = server.register(8, 6, {"a": np.zeros((6, 8), np.float32)})
    reply = client.get(f"/grid/{sid}")
    assert reply.status_code == 200
    assert reply.headers["content-type"].startswith("text/html")
    assert page_sid(reply.text) == sid


def test_unknown_id_gets_a_readable_page(client):
    reply = client.get("/grid/0123456789ab")
    assert reply.status_code == 404
    assert reply.headers["content-type"].startswith("text/html")
    assert "again" in reply.text
    assert "0123456789ab" not in reply.text and "const SID" not in reply.text


@pytest.mark.parametrize("path", [
    "/grid/%22%3Bwindow.PWNED%3Ddocument.domain%3B%22",
    "/grid/%3Cscript%3Ewindow.PWNED%3D1%3C%2Fscript%3E",
    "/grid/x?ref_re=%22%3Bwindow.PWNED%3D1%3B%22",
])
def test_crafted_address_is_not_repeated_in_the_reply(client, path):
    reply = client.get(path)
    assert reply.status_code == 404
    assert "PWNED" not in reply.text


@pytest.mark.parametrize("sid", [
    '";x=1;"', "</script><script>x=1</script>", "a\\", "a\nb", "\u2028", "__LUTS__", "__HDR_CMAP__",
])
def test_any_id_stays_inside_its_string(sid):
    assert page_sid(grid_html(sid)) == sid


def test_other_parameters_cannot_pull_the_id_out_of_its_string():
    html = grid_html(";x=1;", hdr_cmap="__SID__")
    assert html.count(";x=1;") == 1
    assert page_sid(html) == ";x=1;"
