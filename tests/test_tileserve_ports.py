"""Per-user tile-server ports, the Remote-SSH forward helper, and the control
socket and array transfer of the out-of-process mode."""
import json
import os
import pickle
import stat
import subprocess
import sys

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


def test_server_picks_from_user_block(monkeypatch):
    from ocdkit.tileserve import server
    monkeypatch.setenv("OCDKIT_TILESERVE_PORT", "18995,18996")
    assert server._pick_port() in (18995, 18996)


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
    from ocdkit.tileserve.server import _free_port
    client = _proc.spawn(_free_port(), [], control_dir=str(tmp_path))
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
