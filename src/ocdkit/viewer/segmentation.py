"""Server-side segmentation dispatch — bridges HTTP routes to the active plugin.

The viewer remembers which image the plugin ran on last, so that a rebuild with
new settings can use the plugin's intermediate results of that run.
"""

from __future__ import annotations

import base64
import threading
import time
import weakref
from typing import Any, Mapping, Optional, TYPE_CHECKING

import numpy as np

from .assets import append_gui_log
from .exceptions import ImageNotOpen
from .masks import color_new_cells
from .plugins.base import SegmentationPlugin, split_run_result
from .plugins.registry import REGISTRY
from .sample_image import load_image_uint8

if TYPE_CHECKING:
    from .session import SessionState


class ActivePlugin:
    """Singleton tracking which plugin is currently active and what it ran on last.

    The frontend can switch plugins at runtime via ``POST /api/plugin/select``.
    All segmentation requests dispatch through ``current()``.
    """

    def __init__(self) -> None:
        self._name: Optional[str] = None
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        # Plugin name and image of the last run, and for a volume the axis and index of
        # the slice. The reference is weak, so that an image can be freed when it is closed.
        self._last_run: Optional[tuple[str, weakref.ref, tuple]] = None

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

    def _reset_cache(self) -> None:
        # Caller already holds the lock.
        self._last_run = None

    def reset_cache(self) -> None:
        with self._lock:
            self._reset_cache()

    def run(
        self,
        plugin: SegmentationPlugin,
        image: np.ndarray,
        params: Mapping[str, Any],
        *,
        slice_of: Optional[tuple[np.ndarray, int, int]] = None,
        use_gpu: Optional[bool] = None,
        rebuild: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any], float]:
        """Run ``plugin`` on ``image`` and return its mask, extras, and time in ms.

        ``slice_of`` is the volume, axis, and index if ``image`` is one slice of a volume.

        A plugin keeps the intermediate results of one run, no matter who asked for
        it. So runs take turns, and ``rebuild`` uses these results only if the last
        run was on this very image. After any other run they hold other cells, and
        the plugin runs in full.
        """
        source, *where = slice_of or (image,)
        run = (plugin.name, weakref.ref(source), tuple(where))
        with self._run_lock:
            if use_gpu is not None and plugin.set_use_gpu is not None:
                try:
                    plugin.set_use_gpu(bool(use_gpu))
                except Exception as exc:  # pragma: no cover
                    append_gui_log(f"[segment] set_use_gpu failed: {exc}")
            with self._lock:
                last, self._last_run = self._last_run, None   # a failed run leaves nothing
            reuse = (rebuild and plugin.resegment is not None and last is not None
                     and last[0] == plugin.name and last[1]() is source and last[2] == run[2])
            t0 = time.perf_counter()
            raw = plugin.resegment(params) if reuse else plugin.run(image, params)
            plugin_ms = (time.perf_counter() - t0) * 1000.0
            mask, extras = split_run_result(raw)
            if mask.ndim != 2:
                raise RuntimeError(f"plugin {plugin.name!r} returned mask with ndim={mask.ndim}")
            with self._lock:
                self._last_run = run
        return mask, extras, plugin_ms


ACTIVE_PLUGIN = ActivePlugin()


def _build_segment_payload(
    mask: np.ndarray,
    extras: Mapping[str, Any],
    *,
    plugin: SegmentationPlugin,
) -> dict[str, Any]:
    """Assemble the JSON response."""
    h, w = mask.shape
    labels = np.ascontiguousarray(mask.astype(np.uint32, copy=False))
    payload: dict[str, Any] = {
        "plugin": plugin.name,
        "mask": base64.b64encode(labels.tobytes()).decode("ascii"),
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


# The highest label of a volume is read before the cells above it are written.
_store_lock = threading.Lock()


def _store_slice(state: "SessionState", mask: np.ndarray, slice_of: tuple) -> np.ndarray:
    """Write the cells of one slice into the labels of its volume, and return them.

    They get labels above the highest one, so that the cells of different slices
    stay separate.
    """
    from .session import SESSION_MANAGER

    volume, axis, index = slice_of
    labels = np.ascontiguousarray(mask.astype(np.uint32))
    with _store_lock:
        if state.current_volume is not volume:
            raise ImageNotOpen(detail="Another image was opened during the segmentation.")
        known = state.current_mask_volume
        if known is not None:
            labels[labels > 0] += np.uint32(known.max())
            if state.label_group:
                first = max(0, index - 1)       # a cell can touch only the slices next to its own
                near = np.moveaxis(known, axis, 0)[first:index + 2].astype(np.uint32)
                near[index - first] = labels
                state.label_group = color_new_cells(near, np.unique(labels), state.label_group)
        SESSION_MANAGER.set_mask_slice(state, index, labels.tobytes(), "uint32", axis)
    return labels


def _segment(
    settings: Mapping[str, Any] | None,
    state: "SessionState | None",
    *,
    rebuild: bool,
) -> dict[str, Any]:
    from .session import SESSION_MANAGER

    plugin = ACTIVE_PLUGIN.require()
    if state is None:
        state = SESSION_MANAGER.get_or_create(None)
    settings = dict(settings or {})
    asked_for = settings.get("image_path")           # empty for the sample image
    if asked_for is not None and asked_for != str(state.current_path or ""):
        # Tabs of one browser share a session, so another tab can change its image.
        name = state.current_path.name if state.current_path else "The sample image"
        raise ImageNotOpen(detail=f"{name} was opened in another tab. "
                                  "Open this image again to segment it.")
    index, axis = settings.pop("volumeSlice", None), settings.pop("volumeAxis", None)
    volume, slice_of = state.current_volume, None
    if volume is not None:
        axis = int(axis or 0) % volume.ndim
        index = int(state.volume_slice if index is None else index)
        index = max(0, min(index, volume.shape[axis] - 1))
        image, slice_of = volume.take(index, axis), (volume, axis, index)
    elif state.current_image is not None:
        image = state.current_image
    else:
        image = load_image_uint8(as_rgb=True)
    use_gpu = settings.pop("use_gpu", None)
    params = {**plugin.defaults(), **settings}
    mask, extras, plugin_ms = ACTIVE_PLUGIN.run(
        plugin, image, params, slice_of=slice_of, use_gpu=use_gpu, rebuild=rebuild)
    if slice_of is not None:
        mask = _store_slice(state, mask, slice_of)
    payload = _build_segment_payload(mask, extras, plugin=plugin)
    if slice_of is not None:
        payload.update(volumeSlice=index, volumeAxis=axis,
                       canUndo=SESSION_MANAGER.can_undo(state),
                       canRedo=SESSION_MANAGER.can_redo(state))
    payload["timing_ms"] = {"plugin": plugin_ms, "total": plugin_ms}
    return payload


def run_segmentation(
    settings: Mapping[str, Any] | None = None,
    *,
    state: "SessionState | None" = None,
) -> dict[str, Any]:
    """Segment the image of a session with the active plugin.

    Of a volume, this is the slice ``volumeSlice`` along ``volumeAxis`` in
    ``settings``, or else the one last shown. Its cells replace those that the
    volume's labels hold there.
    """
    return _segment(settings, state, rebuild=False)


def run_mask_update(
    settings: Mapping[str, Any] | None = None,
    *,
    state: "SessionState | None" = None,
) -> dict[str, Any]:
    """Segment again with new settings, from the plugin's last run if that was on
    the same image and the plugin has a resegment hook, and in full otherwise."""
    return _segment(settings, state, rebuild=True)
