"""Print a manual VS Code Remote-SSH port-forward setting for live figures.

Not normally needed: ocdkit installs its VS Code extension into a remote window
by itself and the extension forwards each kernel's port (``tileserve.vscode``).
This is the fallback when that is turned off (``OCDKIT_VSCODE_AUTOINSTALL=0``)
or unavailable.

With Remote-SSH the kernel (and its tile server) runs on the remote machine while
VS Code draws the notebook on yours, so the figure's ``http://127.0.0.1:<port>``
must be forwarded from your machine to the remote one. The tile server always
uses the same few ports for a given user (see ``_ports``), so one VS Code setting
covers every kernel on every machine that shares your uid.

Run it ON THE REMOTE MACHINE (a terminal in the Remote-SSH window works)::

    python -m ocdkit.tileserve.forward

then paste the printed block into your VS Code user settings on your own
computer and reconnect. Not needed for JupyterLab in a browser, nor for a kernel
running on the same computer as VS Code.
"""
from __future__ import annotations

import argparse
import json
import os

from ._ports import stable_ports


def vscode_setting(ports) -> dict:
    """The ``remote.SSH.defaultForwardedPorts`` entry for ``ports``."""
    return {"remote.SSH.defaultForwardedPorts": [
        {"name": "ocdkit tiles", "localPort": p, "remotePort": p} for p in ports]}


def instructions(uid=None) -> str:
    ports = stable_ports(uid)
    who = ""
    if uid is None and hasattr(os, "getuid"):
        uid = os.getuid()
    if uid is not None:
        try:
            import pwd
            who = f" for {pwd.getpwuid(int(uid)).pw_name} (uid {uid})"
        except (ImportError, KeyError):
            who = f" for uid {uid}"
    rows = ",\n".join("        " + json.dumps(e) for e in
                      vscode_setting(ports)["remote.SSH.defaultForwardedPorts"])
    block = f'    "remote.SSH.defaultForwardedPorts": [\n{rows}\n    ],'
    return (
        f"ocdkit tile-server ports{who}: {', '.join(map(str, ports))}\n"
        "\n"
        "VS Code Remote-SSH, one-time setup on YOUR computer (not this one):\n"
        "  1. Command Palette > 'Preferences: Open User Settings (JSON)'\n"
        "  2. Add this inside the outer { }:\n"
        "\n"
        f"{block}\n"
        "\n"
        "  3. Reconnect the Remote-SSH window (or reload it).\n"
        "\n"
        "If a setting with that name already exists, merge the entries into it.\n"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uid", type=int, default=None,
                    help="print the setup for another user's uid")
    ap.add_argument("--json", action="store_true", help="print only the settings JSON")
    a = ap.parse_args(argv)
    if a.json:
        print(json.dumps(vscode_setting(stable_ports(a.uid)), indent=2))
    else:
        print(instructions(a.uid), end="")


if __name__ == "__main__":
    main()
