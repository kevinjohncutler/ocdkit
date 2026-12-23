"""HTTP route helpers + DebugAPI for the viewer.

Hosts the routes that depend on the active plugin and the in-process mask
cache. Generic mask ops (n-color, format-labels) live in :mod:`ocdkit.viewer.masks`.
"""

from __future__ import annotations

import base64
import sys
from typing import Any, Mapping, Optional

import numpy as np

from .assets import append_gui_log
from .masks import format_labels as _format_labels
from .segmentation import ACTIVE_PLUGIN, run_mask_update, run_segmentation
from .session import SESSION_COOKIE_NAME, SESSION_MANAGER, SessionState


class DebugAPI:
    """Helper used by the desktop launcher (pywebview js_api) and the FastAPI
    routes. Wraps the plugin-aware operations into a class with a single log
    sink and consistent error envelopes."""

    def log(self, message: str) -> None:
        append_gui_log(str(message))

    # -- segmentation -------------------------------------------------------

    def segment(self, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
        mode = None
        if isinstance(settings, Mapping):
            mode = settings.get("mode")
        state = SESSION_MANAGER.get_or_create(None)
        if mode == "recompute":
            return run_mask_update(settings, state=state)
        return run_segmentation(settings, state=state)

    def resegment(self, settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
        state = SESSION_MANAGER.get_or_create(None)
        return run_mask_update(settings, state=state)

    # -- mask post-processing ----------------------------------------------

    def format_labels(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        try:
            mask_b64 = payload.get("mask")
            width = int(payload.get("width"))
            height = int(payload.get("height"))
        except Exception:
            return {"error": "invalid payload"}
        if not mask_b64 or width <= 0 or height <= 0:
            return {"error": "missing mask/shape"}
        try:
            raw = base64.b64decode(mask_b64)
            arr = np.frombuffer(raw, dtype=np.uint32)
            if arr.size != width * height:
                return {"error": "mask size mismatch"}
            mask = arr.reshape((height, width)).astype(np.int32, copy=False)
        except Exception as exc:
            return {"error": f"decode failed: {exc}"}
        try:
            formatted = _format_labels(mask, clean=False, min_area=1)
        except Exception as exc:
            return {"error": f"format_labels failed: {exc}"}
        encoded = base64.b64encode(
            np.ascontiguousarray(formatted.astype(np.uint32, copy=False)).tobytes()
        ).decode("ascii")
        return {"mask": encoded, "width": int(width), "height": int(height)}

    # -- affinity-graph editing (delegates to plugin if it supports it) ----

    def relabel_from_affinity(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        plugin = ACTIVE_PLUGIN.current()
        if plugin is None or plugin.relabel_from_affinity is None:
            return {"error": "active plugin does not support relabel_from_affinity"}
        try:
            mask_b64 = payload.get("mask")
            width = int(payload.get("width"))
            height = int(payload.get("height"))
        except Exception:
            return {"error": "invalid payload"}
        if not mask_b64 or width <= 0 or height <= 0:
            return {"error": "missing mask/shape"}
        try:
            raw = base64.b64decode(mask_b64)
            arr = np.frombuffer(raw, dtype=np.uint32)
            if arr.size != width * height:
                return {"error": "mask size mismatch"}
            mask = arr.reshape((height, width)).astype(np.int32, copy=False)
        except Exception as exc:
            return {"error": f"decode failed: {exc}"}

        ag = payload.get("affinityGraph")
        if not isinstance(ag, Mapping):
            return {"error": "affinityGraph required"}
        try:
            w = int(ag.get("width"))
            h = int(ag.get("height"))
            steps_list = ag.get("steps")
            enc = ag.get("encoded")
            if w <= 0 or h <= 0:
                return {"error": "invalid affinityGraph size"}
            if not isinstance(steps_list, list) or not isinstance(enc, str):
                return {"error": "invalid affinityGraph payload"}
            raw_aff = base64.b64decode(enc)
            arr_aff = np.frombuffer(raw_aff, dtype=np.uint8)
            s = len(steps_list)
            if arr_aff.size != s * h * w:
                return {"error": "affinityGraph data size mismatch"}
            spatial = arr_aff.reshape((s, h, w))
            steps = np.asarray(steps_list, dtype=np.int16)
        except Exception as exc:
            return {"error": f"invalid affinityGraph: {exc}"}

        try:
            new_labels = plugin.relabel_from_affinity(mask, spatial, steps)
        except Exception as exc:
            import traceback
            print("[relabel_from_affinity] EXCEPTION:", file=sys.stderr)
            traceback.print_exc()
            return {"error": f"{type(exc).__name__}: {exc}"}

        new_labels = np.asarray(new_labels, dtype=np.int32)
        encoded_mask = base64.b64encode(
            np.ascontiguousarray(new_labels.astype(np.uint32, copy=False)).tobytes()
        ).decode("ascii")
        return {
            "mask": encoded_mask,
            "affinityGraph": dict(ag),  # the graph that these labels come from
            "width": int(width),
            "height": int(height),
        }


def _choose_path_osascript(kind: str, default_location: Optional[str] = None) -> Optional[str]:
    try:
        import subprocess
    except Exception:
        return None
    dialog = (
        'choose file with prompt "Select mask file"'
        if kind == "file"
        else 'choose folder with prompt "Select image folder"'
    )
    arguments = []
    if default_location:
        # Open the dialog at this folder (e.g. the source image's directory). It is an
        # argument: if it were part of the script, its name could contain commands.
        dialog += " default location (POSIX file (item 1 of argv))"
        arguments = [str(default_location)]
    script = f"on run argv\nreturn POSIX path of ({dialog})\nend run"
    result = subprocess.run(
        ["osascript", "-e", script, *arguments], capture_output=True, text=True
    )
    if result.returncode != 0:
        return None
    path_value = (result.stdout or "").strip()
    return path_value or None


__all__ = [
    "DebugAPI",
    "_choose_path_osascript",
    "SESSION_COOKIE_NAME",
    "SessionState",
    "SESSION_MANAGER",
]
