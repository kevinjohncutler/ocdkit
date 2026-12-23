"""Which ports the tile server uses (no heavy imports: the Jupyter server
extension reads this too).

The ports are PER USER, derived from the uid, so on a shared machine each user's
kernels land on their own block, and the block is the same on every machine that
shares the uid (k-cloud VMs do). That is what lets a VS Code Remote-SSH user set
up the port forward once (``python -m ocdkit.tileserve.forward``): the kernel's
tile server is always at one of the same few ports. A constant port also keeps
the browser origin constant, so the per-origin GPU shader cache survives kernel
restarts. More kernels than that use the extra ports of the user, which the Jupyter
proxy serves too.
"""
from __future__ import annotations

import os
import socket

PORT_BASE = 18000
PORTS_PER_USER = 4
USER_SLOTS = 250                      # 18000-18999
LEGACY_PORTS = (8137, 8138, 8139, 8140)
EXTRA_PORT_BASE = 19000               # 19000-21999
EXTRA_PORTS_PER_USER = 12


def stable_ports(uid=None) -> tuple:
    """Ports the tile server tries, in order, for this user.

    ``OCDKIT_TILESERVE_PORT`` (one port or a comma list) overrides. Without a
    uid (Windows) the legacy fixed ports are used.
    """
    env = os.environ.get("OCDKIT_TILESERVE_PORT", "").strip()
    if env:
        return tuple(int(p) for p in env.split(",") if p.strip())
    if uid is None:
        getuid = getattr(os, "getuid", None)
        if getuid is None:
            return LEGACY_PORTS
        uid = getuid()
    first = PORT_BASE + (int(uid) % USER_SLOTS) * PORTS_PER_USER
    return tuple(range(first, first + PORTS_PER_USER))


def extra_ports(uid=None) -> tuple:
    """Ports for the kernels of this user that find all stable ports taken."""
    if uid is None:
        uid = getattr(os, "getuid", int)()             # Windows has no uid: the first block
    first = EXTRA_PORT_BASE + (int(uid) % USER_SLOTS) * EXTRA_PORTS_PER_USER
    return tuple(range(first, first + EXTRA_PORTS_PER_USER))


def _answers(port) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.25).close()
        return True
    except OSError:
        return False


def listening_socket() -> socket.socket:
    """A socket that listens on the first free port of this user, or on any free port.

    It listens before it is returned, so no other kernel can take the port while the
    server starts. ``OCDKIT_TILESERVE_HOST`` is the address to listen on: 127.0.0.1, or
    0.0.0.0 to accept other machines too.
    """
    host = os.environ.get("OCDKIT_TILESERVE_HOST", "127.0.0.1")
    for port in (*stable_ports(), *extra_ports()):
        # macOS and Windows let 0.0.0.0 and 127.0.0.1 share a port, and one of the two
        # servers then gets the requests of both.
        if _answers(port):
            continue
        try:
            return socket.create_server((host, port), backlog=2048)
        except OSError:
            continue
    return socket.create_server((host, 0), backlog=2048)
