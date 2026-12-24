"""The VS Code forwarding handshake (ocdkit.tileserve.vscode + vscode_ext/extension.js)."""
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import zipfile
from pathlib import Path

import pytest

from ocdkit.tileserve import vscode as V

LOCAL = "http://127.0.0.1:18008"

# public_url never forwards on Windows: VS Code's remote server runs the kernel on Linux or macOS
forwards = pytest.mark.skipif(os.name == "nt", reason="VS Code forwarding is off on Windows")


@pytest.fixture
def hdir(tmp_path, monkeypatch):
    d = tmp_path / "hs"
    d.mkdir()
    monkeypatch.setenv(V.DIR_ENV, str(d))
    monkeypatch.delenv(V.ENV, raising=False)
    monkeypatch.setattr(V, "_AUTOINSTALL_TRIED", False)
    return d


def _beat(d, pid, host=None):
    host = host or V._host()
    (d / f"ext-{host}-{pid}.json").write_text(json.dumps({"host": host, "pid": pid, "version": "0"}))


def _respond(d, url=None, error=None, delay=0.05):
    """Play the extension: answer the first request file that appears."""
    def run():
        for _ in range(3000):   # the request is late on a busy computer
            reqs = [p for p in d.glob("req-*.json")]
            if reqs:
                time.sleep(delay)
                body = {"url": url} if url else {"error": error}
                reqs[0].with_name(reqs[0].name.replace("req-", "resp-", 1)).write_text(json.dumps(body))
                return
            time.sleep(0.01)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_no_extension_returns_local_immediately(hdir, monkeypatch):
    monkeypatch.delenv("VSCODE_AGENT_FOLDER", raising=False)
    t0 = time.time()
    assert V.public_url(18008, LOCAL) == LOCAL
    assert time.time() - t0 < 0.5
    assert not list(hdir.iterdir())


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_windows_returns_local_without_a_request(hdir):
    _beat(hdir, os.getppid())
    assert V.public_url(18008, LOCAL, timeout=0.3) == LOCAL
    assert not list(hdir.glob("req-*"))


@forwards
def test_forwarded_to_another_local_port(hdir):
    _beat(hdir, os.getppid())                      # our parent plays the extension host
    _respond(hdir, url="http://127.0.0.1:18009/")
    assert V.public_url(18008, LOCAL) == "http://127.0.0.1:18009"
    assert not list(hdir.glob("req-*")) and not list(hdir.glob("resp-*"))   # cleaned up


@forwards
def test_request_names_the_extension_host(hdir):
    _beat(hdir, os.getppid())
    seen = {}

    def grab():
        for _ in range(3000):   # the request is late on a busy computer
            reqs = list(hdir.glob("req-*.json"))
            if reqs:
                seen.update(json.loads(reqs[0].read_text()))
                reqs[0].with_name(reqs[0].name.replace("req-", "resp-", 1)).write_text(
                    json.dumps({"url": LOCAL}))
                return
            time.sleep(0.01)
    threading.Thread(target=grab, daemon=True).start()
    V.public_url(18008, LOCAL)
    assert seen == {"host": V._host(), "pid": os.getpid(), "port": 18008, "ext_pid": os.getppid()}


def test_non_ancestor_extension_is_ignored(hdir, monkeypatch):
    """Another live VS Code window on the same machine must not claim this kernel."""
    monkeypatch.delenv("VSCODE_AGENT_FOLDER", raising=False)
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _beat(hdir, other.pid)
        assert V.find_extension() is None
        assert V.public_url(18008, LOCAL) == LOCAL
    finally:
        other.kill()


def test_other_host_and_dead_pid_are_ignored(hdir):
    _beat(hdir, os.getppid(), host="some-other-vm")   # shared NFS home
    assert V.find_extension() is None
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    _beat(hdir, dead.pid)
    assert V.find_extension() is None


@forwards
def test_error_and_timeout_fall_back(hdir, capsys):
    _beat(hdir, os.getppid())
    _respond(hdir, error="no tunnel")
    assert V.public_url(18008, LOCAL) == LOCAL
    assert "could not forward" in capsys.readouterr().out
    assert V.public_url(18008, LOCAL, timeout=0.3) == LOCAL   # nobody answers
    assert "did not answer" in capsys.readouterr().out


def test_disabled_by_env(hdir, monkeypatch):
    _beat(hdir, os.getppid())
    monkeypatch.setenv(V.ENV, "0")
    assert V.public_url(18008, LOCAL, timeout=0.3) == LOCAL
    assert not list(hdir.glob("req-*"))


def test_vsix_matches_package_json(tmp_path):
    out = V.build_vsix(tmp_path / "x.vsix")
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        assert {"extension.vsixmanifest", "[Content_Types].xml", "extension/package.json",
                "extension/extension.js", "extension/renderer.js", "extension/readme.md", "extension/LICENSE.txt"} <= names
        man = z.read("extension.vsixmanifest").decode()
        pkg = json.loads(z.read("extension/package.json"))
    assert f'Id="{pkg["name"]}"' in man and f'Version="{pkg["version"]}"' in man
    assert f'Publisher="{pkg["publisher"]}"' in man
    assert '"Microsoft.VisualStudio.Code.ExtensionKind" Value="workspace"' in man
    assert pkg["extensionKind"] == ["workspace"]       # must run next to the kernel


def _fake_code(tmp_path, agent, hdir, start=True):
    """A stand-in for VS Code's remote `code` CLI: records the call, 'installs' the
    extension into the agent folder and (optionally) starts it as our parent."""
    log = tmp_path / "code.log"
    script = tmp_path / "bin" / "code"
    script.parent.mkdir()
    beat = (f"open({str(hdir / f'ext-{V._host()}-{os.getppid()}.json')!r},'w').write("
            f"json.dumps({{'host':{V._host()!r},'pid':{os.getppid()},'version':'0'}}))") if start else ""
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, sys
        open({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')
        os.makedirs(os.path.join({str(agent)!r}, 'extensions', 'kevinjohncutler.ocdkit-tiles-0.2.0'), exist_ok=True)
        {beat}
        """))
    script.chmod(0o755)
    return script, log


@forwards
def test_autoinstall_once_then_forwards(hdir, tmp_path, monkeypatch, capsys):
    agent = tmp_path / "agent"
    (agent / "extensions").mkdir(parents=True)
    script, log = _fake_code(tmp_path, agent, hdir)
    monkeypatch.setenv("VSCODE_AGENT_FOLDER", str(agent))
    monkeypatch.setenv("VSCODE_IPC_HOOK_CLI", "/nonexistent.sock")
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv(V.AUTOINSTALL_ENV, raising=False)
    _respond(hdir, url="http://127.0.0.1:18008/")
    assert V.public_url(18008, LOCAL) == LOCAL
    calls = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(calls) == 1 and calls[0][0] == "--install-extension" and calls[0][1].endswith(".vsix")
    assert "installed the 'ocdkit live figures'" in capsys.readouterr().out
    assert V.installed_versions() == ["0.2.0"]


def test_autoinstall_skipped_outside_vscode_or_when_disabled(hdir, tmp_path, monkeypatch):
    agent = tmp_path / "agent"
    (agent / "extensions").mkdir(parents=True)
    script, log = _fake_code(tmp_path, agent, hdir)
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("VSCODE_AGENT_FOLDER", raising=False)
    monkeypatch.delenv("VSCODE_IPC_HOOK_CLI", raising=False)
    assert V.public_url(18008, LOCAL) == LOCAL                  # JupyterLab, local VS Code
    monkeypatch.setenv("VSCODE_AGENT_FOLDER", str(agent))
    monkeypatch.setenv("VSCODE_IPC_HOOK_CLI", "/nonexistent.sock")
    monkeypatch.setenv(V.AUTOINSTALL_ENV, "0")
    assert V.public_url(18008, LOCAL) == LOCAL
    assert not log.exists()


@forwards
def test_autoinstall_does_not_reinstall_a_disabled_extension(hdir, tmp_path, monkeypatch, capsys):
    agent = tmp_path / "agent"
    (agent / "extensions" / "kevinjohncutler.ocdkit-tiles-0.2.0").mkdir(parents=True)
    script, log = _fake_code(tmp_path, agent, hdir, start=False)
    monkeypatch.setenv("VSCODE_AGENT_FOLDER", str(agent))
    monkeypatch.setenv("VSCODE_IPC_HOOK_CLI", "/nonexistent.sock")
    monkeypatch.setenv("PATH", f"{script.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(V, "_wait_for_extension", lambda s: None)
    assert V.public_url(18008, LOCAL) == LOCAL
    assert not log.exists()
    assert "installed but not running" in capsys.readouterr().out


_NODE_HARNESS = r"""
const Module = require('module');
const port = Number(process.env.FAKE_LOCAL_PORT);
const stub = {
  env: { remoteName: 'ssh-remote',
         asExternalUri: async (u) => ({ toString: () => 'http://127.0.0.1:' + port + '/' }) },
  Uri: { parse: (s) => ({ s }) },
  window: { createOutputChannel: () => ({ info() {}, warn() {}, error() {}, show() {}, dispose() {} }) },
  commands: { registerCommand: () => ({ dispose() {} }) },
};
const load = Module._load;
Module._load = function (req, ...rest) { return req === 'vscode' ? stub : load.call(this, req, ...rest); };
const ext = require(process.argv[2]);
const ctx = { subscriptions: [] };
ext.activate(ctx);
// async: a blocking child would freeze the extension's watcher (VS Code never does)
require('child_process').execFile(process.argv[3], ['-c',
  'from ocdkit.tileserve import vscode as v; print(v.public_url(18008, "http://127.0.0.1:18008", timeout=10))'],
  { env: process.env }, (err, stdout, stderr) => {
    ctx.subscriptions.forEach((d) => d.dispose());
    if (err) { console.error(stderr); process.exit(1); }
    console.log(JSON.stringify({ out: stdout.trim() }));
    process.exit(0);
  });
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.skipif(sys.platform == "win32", reason="extension is POSIX-only")
def test_real_extension_js_with_python_kernel(hdir, tmp_path):
    """extension.js (with a stub vscode module) launches a Python 'kernel' that runs
    the real handshake: ancestry match, request, asExternalUri, response."""
    h = tmp_path / "harness.js"
    h.write_text(_NODE_HARNESS)
    env = dict(os.environ, FAKE_LOCAL_PORT="18011", OCDKIT_VSCODE_DIR=str(hdir))
    env.pop("VSCODE_AGENT_FOLDER", None)
    r = subprocess.run(["node", str(h), str(V.EXT_SRC / "extension.js"), sys.executable],
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout.strip().splitlines()[-1])["out"] == "http://127.0.0.1:18011"
    assert not list(hdir.glob("ext-*")), "heartbeat removed on dispose"
