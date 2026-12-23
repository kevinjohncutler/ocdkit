"""Per-user tile-server ports, kernels that share them, the Remote-SSH forward helper, and the control
socket and array transfer of the out-of-process mode."""
import json
import os
import pickle
import socket
import stat
import subprocess
import sys
import time

import numpy as np
import pytest

from ocdkit.tileserve import _ports, forward


@pytest.fixture(autouse=True)
def _no_port_env(monkeypatch):
    monkeypatch.delenv("OCDKIT_TILESERVE_PORT", raising=False)


@pytest.mark.parametrize("uid, first", [
    (150002, 18008),     # k-cloud uids
    (150008, 18032),
    (501, 18004),        # first macOS user
    (0, 18000),
    (249, 18996),        # last slot stays inside 18000-18999
])
def test_stable_ports_per_user(uid, first):
    assert _ports.stable_ports(uid) == tuple(range(first, first + 4))


def test_stable_ports_distinct_for_neighboring_uids():
    blocks = [set(_ports.stable_ports(u)) for u in range(150000, 150250)]
    assert len(set().union(*blocks)) == 250 * 4


def test_stable_ports_env_override(monkeypatch):
    monkeypatch.setenv("OCDKIT_TILESERVE_PORT", "9001, 9002")
    assert _ports.stable_ports(150008) == (9001, 9002)


def test_stable_ports_without_uid(monkeypatch):
    monkeypatch.delattr(os, "getuid", raising=False)
    assert _ports.stable_ports() == _ports.LEGACY_PORTS


# A kernel: starts the server at a given time, prints its address and whether it serves
# its own figure, and ends when its input closes.
_KERNEL = """
import sys, time, urllib.request
from ocdkit.tileserve import server
import uvicorn, fastapi
print("ready", flush=True)
time.sleep(max(0, float(sys.stdin.readline()) - time.time()))
url = server.ensure_server()
sid = server.register_pending(8, 8, ["a"])
try:
    status = urllib.request.urlopen(f"{url}/info/{sid}", timeout=10).status
except Exception as error:
    status = error
print(url, status, flush=True)
sys.stdin.readline()
"""


@pytest.fixture
def kernels():
    """Start kernels at the same moment; gives their processes and what they print."""
    started = []

    def start(n, ports, **env):
        new = [subprocess.Popen(
            [sys.executable, "-c", _KERNEL], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env={**os.environ, "OCDKIT_TILESERVE_PORT": ",".join(map(str, ports)), **env}) for _ in range(n)]
        started.extend(new)
        assert [p.stdout.readline() for p in new] == ["ready\n"] * n
        at = time.time() + 0.5
        for p in new:
            p.stdin.write(f"{at}\n")
            p.stdin.flush()
        return new, [next(line for line in p.stdout if line.startswith("http")).strip() for p in new]

    yield start
    for p in started:
        p.kill()
        p.communicate()


def _free_ports(n):
    socks = [socket.create_server(("127.0.0.1", 0)) for _ in range(n)]
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


@pytest.mark.parametrize("env", [{}, pytest.param({"OCDKIT_TILESERVE_OOP": "1"}, marks=pytest.mark.skipif(
    sys.platform == "win32", reason="AF_UNIX control socket"))], ids=["thread", "process"])
def test_kernels_that_start_together_serve_their_own_figures(kernels, env):
    ports = _free_ports(3)
    _, printed = kernels(3, ports, **env)
    assert sorted(printed) == sorted(f"http://127.0.0.1:{port} 200" for port in ports)


def test_restarted_kernel_keeps_its_port(kernels):
    ports = _free_ports(2)
    (first,), (printed,) = kernels(1, ports)
    assert printed == f"http://127.0.0.1:{ports[0]} 200"
    with socket.create_connection(("127.0.0.1", ports[0])) as page:      # stays open
        page.sendall(b"GET /info/x HTTP/1.1\r\nHost: a\r\n\r\n")
        assert page.recv(4096)
        first.kill()
        first.wait()
        assert kernels(1, ports)[1] == [printed]


def test_reset_server_keeps_the_port(monkeypatch):
    from ocdkit.tileserve import server
    server.reset_server()
    monkeypatch.setenv("OCDKIT_TILESERVE_PORT", ",".join(map(str, _free_ports(2))))
    url = server.ensure_server()
    server.reset_server()
    try:
        assert server.ensure_server() == url
    finally:
        server.reset_server()


@pytest.mark.parametrize("taken_on, host", [("127.0.0.1", "127.0.0.1"), ("", "127.0.0.1"), ("127.0.0.1", "0.0.0.0")])
def test_taken_port_is_skipped(monkeypatch, taken_on, host):
    monkeypatch.setenv("OCDKIT_TILESERVE_HOST", host)
    with socket.create_server((taken_on, 0)) as taken:
        free = _free_ports(1)[0]
        monkeypatch.setenv("OCDKIT_TILESERVE_PORT", f"{taken.getsockname()[1]},{free}")
        with _ports.listening_socket() as sock:
            assert sock.getsockname() == (host, free)


def test_fifth_kernel_gets_a_port_the_proxy_allows(monkeypatch):
    pytest.importorskip("jupyter_server")
    from ocdkit.tileserve import jupyter_ext
    taken = [_ports.listening_socket() for _ in range(6)]
    try:
        ports = [s.getsockname()[1] for s in taken]
        assert len(set(ports)) == 6
        assert {str(p) for p in ports} <= jupyter_ext._ALLOWED_PORTS
    finally:
        for s in taken:
            s.close()


def test_extra_ports_are_per_user():
    blocks = [_ports.extra_ports(u) for u in range(150000, 150250)]
    every = {p for b in blocks for p in b} | {p for u in range(250) for p in _ports.stable_ports(u)}
    assert len(every) == 250 * (_ports.EXTRA_PORTS_PER_USER + 4)


def test_forward_setting_matches_ports():
    ports = _ports.stable_ports(150008)
    entries = forward.vscode_setting(ports)["remote.SSH.defaultForwardedPorts"]
    assert [(e["localPort"], e["remotePort"]) for e in entries] == [(p, p) for p in ports]


def test_forward_instructions_paste_as_json():
    text = forward.instructions(150008)
    # the indented block between the blank lines is valid inside a settings object
    block = text.split("\n\n")[2]
    parsed = json.loads("{" + block.rstrip().rstrip(",") + "}")
    assert parsed["remote.SSH.defaultForwardedPorts"][0]["remotePort"] == 18032


def test_jupyter_ext_allows_user_block():
    pytest.importorskip("jupyter_server")
    from ocdkit.tileserve import jupyter_ext
    assert {str(p) for p in _ports.stable_ports()} <= jupyter_ext._ALLOWED_PORTS
    assert "8137" in jupyter_ext._ALLOWED_PORTS          # older ocdkit kernels


@pytest.mark.skipif(sys.platform == "win32", reason="AF_UNIX control socket")
def test_oop_control_socket_is_private(tmp_path):
    pytest.importorskip("uvicorn")
    from ocdkit.tileserve import _proc
    client = _proc.spawn([], control_dir=str(tmp_path))
    try:
        d = client._private_dir
        # pytest's tmp_path is too long for an AF_UNIX path on macOS -> /tmp fallback
        assert os.path.dirname(d) in (str(tmp_path), "/tmp")
        assert len(os.path.join(d, "ctl.sock").encode()) <= 104
        assert stat.S_IMODE(os.stat(d).st_mode) == 0o700
        assert os.path.exists(os.path.join(d, "ctl.sock"))
    finally:
        client.close()
    assert not os.path.exists(d)


@pytest.mark.skipif(sys.platform == "win32", reason="AF_UNIX control socket")
def test_large_array_reaches_the_other_process():
    from ocdkit.tileserve import _proc
    array, blocks = np.arange(20000.0), []
    message = pickle.dumps(_proc._externalize(array, blocks))
    try:
        assert blocks                                    # large enough for shared memory
        child = subprocess.run([sys.executable, "-c", (
            "import pickle, sys; from ocdkit.tileserve import _proc;"
            "array = _proc._internalize(pickle.load(sys.stdin.buffer));"
            "sys.stdout.buffer.write(array.tobytes())")],
            input=message, capture_output=True, timeout=60)
        assert child.stdout == array.tobytes(), child.stderr.decode()
        assert b"leaked" not in child.stderr             # a warning at exit
    finally:
        for block in blocks:
            block.close()
            block.unlink()                               # fails when the child freed it
