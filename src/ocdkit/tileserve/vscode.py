"""Ask the ocdkit VS Code extension to forward this kernel's tile server port.

With VS Code's remote server (Remote-SSH, Tunnels, WSL, Dev Containers,
Codespaces) notebook outputs are drawn on the user's computer, so a figure's
``http://127.0.0.1:<port>`` must be forwarded there. The ``ocdkit-tiles`` VS Code
extension (sources in ``vscode_ext/`` next to this module) runs next to the
kernel and forwards on request. This module is the kernel's half of that
handshake (see ``vscode_ext/extension.js`` for the file protocol), and builds
and installs the extension.

Nothing happens unless the kernel was launched by VS Code's remote server, so
JupyterLab, local VS Code and plain Python are untouched. There, if the
extension is missing, the kernel installs it into that VS Code window once
(``OCDKIT_VSCODE_AUTOINSTALL=0`` to skip). ``OCDKIT_VSCODE_FORWARD=0`` turns all
of it off.

Command line::

    python -m ocdkit.tileserve.vscode install   # into the VS Code window of this terminal
    python -m ocdkit.tileserve.vscode build OUT.vsix
    python -m ocdkit.tileserve.vscode status
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path

ENV = "OCDKIT_VSCODE_FORWARD"
TIMEOUT_ENV = "OCDKIT_VSCODE_FORWARD_TIMEOUT"
DIR_ENV = "OCDKIT_VSCODE_DIR"


def handshake_dir() -> Path:
    d = os.environ.get(DIR_ENV)
    return Path(d) if d else Path.home() / ".cache" / "ocdkit" / "vscode"


def _host() -> str:
    return socket.gethostname()   # what Node's os.hostname() reports


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _parent(pid: int):
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            stat = fh.read().decode(errors="replace")
        return int(stat.rsplit(")", 1)[1].split()[1])    # field 4, after "(comm)"
    except (OSError, IndexError, ValueError):
        pass
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _ancestors(pid: int) -> list:
    seen = []
    while pid and pid > 1 and len(seen) < 64:
        pid = _parent(pid)
        if pid is None or pid in seen:
            break
        seen.append(pid)
    return seen


def find_extension():
    """The live extension heartbeat for the VS Code window running this kernel,
    or None. Matched by process ancestry: the extension host launched the kernel."""
    d = handshake_dir()
    host = _host()
    try:
        names = os.listdir(d)
    except OSError:
        return None
    beats = {}
    for n in names:
        if not (n.startswith(f"ext-{host}-") and n.endswith(".json")):
            continue
        try:
            rec = json.loads((d / n).read_text())
            pid = int(rec["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if rec.get("host") == host and _alive(pid):
            beats[pid] = rec
    if not beats:
        return None
    for pid in _ancestors(os.getpid()):
        if pid in beats:
            return beats[pid]
    return None


def _write_atomic(path: Path, obj) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def public_url(port: int, local_url: str, timeout: float | None = None) -> str:
    """The URL a notebook output should use for the tile server on ``port``.

    ``local_url`` unless the ocdkit VS Code extension forwards for this kernel,
    in which case the forwarded address on the user's computer (normally the
    same ``http://127.0.0.1:<port>``)."""
    if os.environ.get(ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return local_url
    if os.name == "nt":
        return local_url
    ext = find_extension()
    if ext is None:
        ext = _autoinstall()
    else:
        _maybe_upgrade(ext)
    if ext is None:
        return local_url
    if timeout is None:
        timeout = float(os.environ.get(TIMEOUT_ENV, "10"))
    d = handshake_dir()
    stem = f"{_host()}-{os.getpid()}-{int(port)}.json"
    req, resp = d / f"req-{stem}", d / f"resp-{stem}"
    try:
        resp.unlink(missing_ok=True)
        _write_atomic(req, {"host": _host(), "pid": os.getpid(), "port": int(port),
                            "ext_pid": int(ext["pid"])})
        deadline = time.time() + timeout
        while time.time() < deadline:
            if resp.exists():
                try:
                    r = json.loads(resp.read_text())
                except ValueError:
                    time.sleep(0.02)
                    continue
                url = r.get("url") if isinstance(r, dict) else None
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    return url.rstrip("/")
                print(f"[tileserve] VS Code could not forward port {port}: "
                      f"{(r or {}).get('error', r)}")
                return local_url
            time.sleep(0.02)
        print(f"[tileserve] the ocdkit VS Code extension did not answer within {timeout:g} s; "
              f"figures use {local_url}")
        return local_url
    except OSError as e:
        print(f"[tileserve] VS Code forwarding handshake failed: {e}")
        return local_url
    finally:
        for p in (req, resp):
            try:
                p.unlink()
            except OSError:
                pass


# ── building and installing the extension ────────────────────────────────────
EXT_SRC = Path(__file__).with_name("vscode_ext")
AUTOINSTALL_ENV = "OCDKIT_VSCODE_AUTOINSTALL"
_AUTOINSTALL_TRIED = False


def ext_manifest() -> dict:
    return json.loads((EXT_SRC / "package.json").read_text())


def ext_id() -> str:
    m = ext_manifest()
    return f"{m['publisher']}.{m['name']}"


def _version_tuple(v: str):
    try:
        return tuple(int(x) for x in v.split("-")[0].split("."))
    except ValueError:
        return (0,)


def build_vsix(out) -> Path:
    """Write the extension as a ``.vsix`` (a zip with a manifest) to ``out``.
    Pure Python: the same layout ``vsce package`` produces, no Node needed."""
    import zipfile
    from xml.sax.saxutils import escape as _x
    m = ext_manifest()
    kinds = ",".join(m.get("extensionKind", []))
    manifest = f"""<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011" xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{_x(m['name'])}" Version="{_x(m['version'])}" Publisher="{_x(m['publisher'])}" />
    <DisplayName>{_x(m.get('displayName', m['name']))}</DisplayName>
    <Description xml:space="preserve">{_x(m.get('description', ''))}</Description>
    <Tags>{_x(','.join(m.get('keywords', [])))}</Tags>
    <Categories>{_x(','.join(m.get('categories', [])))}</Categories>
    <GalleryFlags>Public</GalleryFlags>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{_x(m['engines']['vscode'])}" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionDependencies" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionPack" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExtensionKind" Value="{_x(kinds)}" />
      <Property Id="Microsoft.VisualStudio.Code.LocalizedLanguages" Value="" />
      <Property Id="Microsoft.VisualStudio.Code.ExecutesCode" Value="true" />
      <Property Id="Microsoft.VisualStudio.Services.Links.Source" Value="{_x(m['repository']['url'])}" />
      <Property Id="Microsoft.VisualStudio.Services.GitHubFlavoredMarkdown" Value="true" />
    </Properties>
    <License>extension/LICENSE.txt</License>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.Details" Path="extension/readme.md" Addressable="true" />
    <Asset Type="Microsoft.VisualStudio.Services.Content.License" Path="extension/LICENSE.txt" Addressable="true" />
  </Assets>
</PackageManifest>
"""
    types = ('<?xml version="1.0" encoding="utf-8"?>\n'
             '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension=".json" ContentType="application/json"/>'
             '<Default Extension=".js" ContentType="application/javascript"/>'
             '<Default Extension=".md" ContentType="text/markdown"/>'
             '<Default Extension=".txt" ContentType="text/plain"/>'
             '<Default Extension=".vsixmanifest" ContentType="text/xml"/>'
             '</Types>')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("extension.vsixmanifest", manifest)
        z.writestr("[Content_Types].xml", types)
        z.write(EXT_SRC / "package.json", "extension/package.json")
        z.write(EXT_SRC / "extension.js", "extension/extension.js")
        z.write(EXT_SRC / "renderer.js", "extension/renderer.js")
        z.write(EXT_SRC / "README.md", "extension/readme.md")
        z.write(EXT_SRC / "LICENSE", "extension/LICENSE.txt")
    return out


def vscode_cli():
    """The ``code`` command of the VS Code window that launched this process
    (its remote CLI under VS Code's remote server), or None."""
    import shutil
    if not os.environ.get("VSCODE_IPC_HOOK_CLI"):
        return None
    return shutil.which("code")


def under_vscode_server() -> bool:
    """True when VS Code's remote server (Remote-SSH, Tunnels, WSL, Dev
    Containers, Codespaces) launched this process."""
    return bool(os.environ.get("VSCODE_AGENT_FOLDER") and os.environ.get("VSCODE_IPC_HOOK_CLI"))


def installed_versions() -> list:
    """Versions of this extension installed in the VS Code server running this
    process (empty when unknown)."""
    agent = os.environ.get("VSCODE_AGENT_FOLDER")
    if not agent:
        return []
    pre = ext_id().lower() + "-"
    try:
        names = os.listdir(Path(agent) / "extensions")
    except OSError:
        return []
    return sorted((n[len(pre):] for n in names if n.lower().startswith(pre)), key=_version_tuple)


def install(cli=None, timeout: float = 120) -> tuple:
    """Install the bundled extension with ``code --install-extension``.
    Returns ``(ok, output)``."""
    import tempfile
    cli = cli or vscode_cli()
    if cli is None:
        import shutil
        cli = shutil.which("code")
    if cli is None:
        return False, "no `code` command found; run this from a terminal inside the VS Code window"
    with tempfile.TemporaryDirectory(prefix="ocdkit-vsix-") as td:
        vsix = build_vsix(Path(td) / f"{ext_id()}-{ext_manifest()['version']}.vsix")
        try:
            r = subprocess.run([cli, "--install-extension", str(vsix), "--force"],
                               capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as e:
            return False, str(e)
    out = (r.stdout + r.stderr).strip()
    return r.returncode == 0, out


def _wait_for_extension(seconds: float):
    deadline = time.time() + seconds
    while True:
        ext = find_extension()
        if ext is not None or time.time() >= deadline:
            return ext
        time.sleep(0.1)


def _autoinstall():
    """Install the extension into the VS Code window that launched this kernel,
    once, and wait for it to start. Returns its heartbeat or None."""
    global _AUTOINSTALL_TRIED
    if _AUTOINSTALL_TRIED or not under_vscode_server():
        return None
    if os.environ.get(AUTOINSTALL_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    _AUTOINSTALL_TRIED = True
    want = ext_manifest()["version"]
    have = installed_versions()
    if have and _version_tuple(have[-1]) >= _version_tuple(want):
        # Installed but not (yet) running for this window: it may still be
        # starting, or be disabled. Never reinstall over the user's choice.
        ext = _wait_for_extension(3.0)
        if ext is None:
            print("[ocdkit] the 'ocdkit live figures' VS Code extension is installed but not "
                  "running in this window; enable it or reload the window, then restart the kernel.")
        return ext
    cli = vscode_cli()
    if cli is None:
        return None
    ok, out = install(cli)
    if not ok:
        print(f"[ocdkit] could not install the 'ocdkit live figures' VS Code extension: {out}")
        return None
    print("[ocdkit] installed the 'ocdkit live figures' VS Code extension so live figures work "
          "over the remote connection (once per machine; OCDKIT_VSCODE_AUTOINSTALL=0 to skip).")
    ext = _wait_for_extension(20.0)
    if ext is None:
        print("[ocdkit] the extension is installed but has not started; reload the VS Code "
              "window, then restart the kernel.")
    return ext


def _maybe_upgrade(ext) -> None:
    """An older extension is running for this window: install the bundled one
    (once per kernel). VS Code switches to it after a window reload."""
    global _AUTOINSTALL_TRIED
    if _AUTOINSTALL_TRIED or not under_vscode_server():
        return
    if os.environ.get(AUTOINSTALL_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return
    want = ext_manifest()["version"]
    running = str(ext.get("version", "0"))
    have = installed_versions()
    if _version_tuple(running) >= _version_tuple(want):
        return
    _AUTOINSTALL_TRIED = True
    if have and _version_tuple(have[-1]) >= _version_tuple(want):
        print(f"[ocdkit] the 'ocdkit live figures' VS Code extension {want} is installed but this "
              f"window still runs {running}; reload the window to use it.")
        return
    cli = vscode_cli()
    if cli is None:
        return
    ok, out = install(cli)
    if ok:
        print(f"[ocdkit] updated the 'ocdkit live figures' VS Code extension to {want}; reload the "
              "window (Developer: Reload Window) to use it. Figures keep working meanwhile.")
    else:
        print(f"[ocdkit] could not update the 'ocdkit live figures' VS Code extension: {out}")


def status() -> str:
    lines = [
        f"handshake dir:       {handshake_dir()}",
        f"VS Code server:      {'yes' if under_vscode_server() else 'no'}",
        f"VS Code CLI:         {vscode_cli()}",
        f"bundled extension:   {ext_id()} {ext_manifest()['version']}",
        f"installed versions:  {', '.join(installed_versions()) or '-'}",
        f"running for me:      {find_extension()}",
    ]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m ocdkit.tileserve.vscode",
                                 description="the ocdkit live figures VS Code extension")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("install", help="install it into the VS Code window of this terminal")
    b = sub.add_parser("build", help="write the .vsix")
    b.add_argument("out", type=Path)
    sub.add_parser("status", help="show what this process sees")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(build_vsix(a.out))
    elif a.cmd == "status":
        print(status())
    else:
        ok, out = install()
        print(out)
        if ok:
            print("Installed. Kernels started from now on forward their figures automatically.")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
