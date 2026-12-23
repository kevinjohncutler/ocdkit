"""Server-side segmentation dispatch — bridges HTTP routes to the active plugin.

The viewer keeps a small per-process cache of the most recent segmentation
result so that a rebuild or an affinity-graph edit can use it without
re-running the plugin.
"""

from __future__ import annotations

import base64
import threading
import time
from typing import Any, Mapping, Optional, TYPE_CHECKING

import numpy as np

from .assets import append_gui_log
from .plugins.base import SegmentationPlugin, split_run_result
from .plugins.registry import REGISTRY
from .sample_image import load_image_uint8

if TYPE_CHECKING:
    from .session import SessionState


class ActivePlugin:
    """Singleton tracking which plugin is currently active and the last result.

    The frontend can switch plugins at runtime via ``POST /api/plugin/select``.
    All segmentation requests dispatch through ``current()``.

    Caches the base64 encoding of the last mask so repeated reads don't encode
    the same array again (issue #7).
    """

    def __init__(self) -> None:
        self._name: Optional[str] = None
        self._lock = threading.Lock()
        self._last_mask: Optional[np.ndarray] = None
        self._last_extras: dict[str, Any] = {}
        self._encoded_mask: Optional[str] = None

    def select(self, name: Optional[str]) -> Optional[SegmentationPlugin]:
        """Set the active plugin by name. ``None`` clears it."""
        with self._lock:
            if name is None:
                self._name = None
                self._reset_cache()
                return None
            plugin = REGISTRY.get(name)
            if plugin.warmup is not None:
                # Best effort — model warmup is handled separately by the route
                pass
            self._name = name
            self._reset_cache()
            return plugin

    def name(self) -> Optional[str]:
        with self._lock:
            return self._name

    def current(self) -> Optional[SegmentationPlugin]:
        """Return the currently selected plugin, auto-selecting a default when
        none has been chosen.

        Selection order when nothing is set: prefer ``omnipose`` if registered
        (the "real" segmentation), otherwise the first registered plugin
        alphabetically. The built-in ``threshold`` (skimage) plugin always
        ships, so this guarantees there's always an active plugin if at least
        one is registered.
        """
        with self._lock:
            if self._name is not None:
                try:
                    return REGISTRY.get(self._name)
                except KeyError:
                    self._name = None
        all_plugins = REGISTRY.all()
        if not all_plugins:
            return None
        by_name = {p.name: p for p in all_plugins}
        chosen = by_name.get("omnipose") or sorted(all_plugins, key=lambda p: p.name)[0]
        with self._lock:
            self._name = chosen.name
        return chosen

    def require(self) -> SegmentationPlugin:
        plugin = self.current()
        if plugin is None:
            raise RuntimeError(
                "no active plugin — register one or POST /api/plugin/select first"
            )
        return plugin

    def has_cache(self) -> bool:
        with self._lock:
            return self._last_mask is not None

    def get_last_mask(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._last_mask is None else self._last_mask.copy()

    def get_last_extras(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_extras)

    def _reset_cache(self) -> None:
        # Caller already holds the lock.
        self._last_mask = None
        self._last_extras = {}
        self._encoded_mask = None

    def reset_cache(self) -> None:
        with self._lock:
            self._reset_cache()

    def store_result(self, mask: np.ndarray, extras: Mapping[str, Any]) -> None:
        with self._lock:
            self._last_mask = np.ascontiguousarray(mask.astype(np.uint32, copy=False))
            self._last_extras = dict(extras)
            # Invalidate base64 cache; lazily re-encoded on first read.
            self._encoded_mask = None

    def get_encoded_mask(self) -> Optional[str]:
        """Return base64-encoded uint32 mask bytes, computing once and caching."""
        with self._lock:
            if self._encoded_mask is not None:
                return self._encoded_mask
            if self._last_mask is None:
                return None
            self._encoded_mask = base64.b64encode(self._last_mask.tobytes()).decode("ascii")
            return self._encoded_mask


ACTIVE_PLUGIN = ActivePlugin()


def _build_segment_payload(
    mask: np.ndarray,
    extras: Mapping[str, Any],
    *,
    plugin: SegmentationPlugin,
) -> dict[str, Any]:
    """Assemble the JSON response from the cached (already-encoded) state."""
    h, w = mask.shape
    payload: dict[str, Any] = {
        "plugin": plugin.name,
        # Pull from cache instead of re-encoding (issue #7).
        "mask": ACTIVE_PLUGIN.get_encoded_mask(),
        "width": int(w),
        "height": int(h),
        "canRebuild": plugin.resegment is not None,
    }
    # Pass through plugin-supplied extras (flow overlay, affinity graph, points,
    # etc.). Names are conventional and rendered by the frontend if present:
    # flowOverlay, distanceOverlay, affinityGraph, points.
    for key, value in extras.items():
        if key in payload:
            continue
        payload[key] = value
    return payload


def run_segmentation(
    settings: Mapping[str, Any] | None = None,
    *,
    state: "SessionState | None" = None,
) -> dict[str, Any]:
    """Dispatch a full segment to the active plugin and cache the result."""
    from .session import SESSION_MANAGER

    plugin = ACTIVE_PLUGIN.require()
    if state is None:
        state = SESSION_MANAGER.get_or_create(None)
    image = state.current_image if state.current_image is not None else load_image_uint8(as_rgb=True)

    if isinstance(settings, Mapping) and "use_gpu" in settings and plugin.set_use_gpu is not None:
        try:
            plugin.set_use_gpu(bool(settings["use_gpu"]))
        except Exception as exc:  # pragma: no cover
            append_gui_log(f"[segment] set_use_gpu failed: {exc}")

    params = dict(plugin.defaults())
    if isinstance(settings, Mapping):
        for k, v in settings.items():
            if k != "use_gpu":
                params[k] = v

    t0 = time.perf_counter()
    raw = plugin.run(image, params)
    plugin_ms = (time.perf_counter() - t0) * 1000.0
    mask, extras = split_run_result(raw)
    if mask.ndim != 2:
        raise RuntimeError(f"plugin {plugin.name!r} returned mask with ndim={mask.ndim}")

    ACTIVE_PLUGIN.store_result(mask, extras)
    payload = _build_segment_payload(mask, extras, plugin=plugin)
    payload["timing_ms"] = {"plugin": plugin_ms, "total": plugin_ms}
    return payload


def run_mask_update(
    settings: Mapping[str, Any] | None = None,
    *,
    state: "SessionState | None" = None,
) -> dict[str, Any]:
    """Re-run mask reconstruction using the plugin's resegment hook (or full re-run)."""
    plugin = ACTIVE_PLUGIN.require()
    if plugin.resegment is None or not ACTIVE_PLUGIN.has_cache():
        return run_segmentation(settings, state=state)

    if isinstance(settings, Mapping) and "use_gpu" in settings and plugin.set_use_gpu is not None:
        try:
            plugin.set_use_gpu(bool(settings["use_gpu"]))
        except Exception as exc:  # pragma: no cover
            append_gui_log(f"[rebuild] set_use_gpu failed: {exc}")

    params = dict(plugin.defaults())
    if isinstance(settings, Mapping):
        for k, v in settings.items():
            if k != "use_gpu":
                params[k] = v

    t0 = time.perf_counter()
    raw = plugin.resegment(params)
    plugin_ms = (time.perf_counter() - t0) * 1000.0
    mask, extras = split_run_result(raw)
    if mask.ndim != 2:
        raise RuntimeError(f"plugin {plugin.name!r}.resegment returned ndim={mask.ndim}")

    ACTIVE_PLUGIN.store_result(mask, extras)
    payload = _build_segment_payload(mask, extras, plugin=plugin)
    payload["timing_ms"] = {"plugin": plugin_ms, "total": plugin_ms}
    return payload
