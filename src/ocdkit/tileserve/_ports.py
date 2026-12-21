"""Which ports the tile server uses (no heavy imports: the Jupyter server
extension reads this too).

The ports are PER USER, derived from the uid, so on a shared machine each user's
kernels land on their own block, and the block is the same on every machine that
shares the uid (k-cloud VMs do). That is what lets a VS Code Remote-SSH user set
up the port forward once (``python -m ocdkit.tileserve.forward``): the kernel's
tile server is always at one of the same few ports. A constant port also keeps
the browser origin constant, so the per-origin GPU shader cache survives kernel
restarts.
"""
from __future__ import annotations

import os

PORT_BASE = 18000
PORTS_PER_USER = 4
USER_SLOTS = 250                      # 18000-18999
LEGACY_PORTS = (8137, 8138, 8139, 8140)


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
