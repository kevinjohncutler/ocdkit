"""Any numeric array in a form that the tile viewer can draw.

The page draws two kinds of layers: single-channel float32 between two limits (``mode``
"intensity", colored on the GPU), and color (``mode`` "rgb") as 8-bit RGBA or as float32
RGB(A) in linear light from 0 to 1. NumPy arrays come in many more types, so they are
converted here, once, when they are added to a source.
"""
from __future__ import annotations

import math

import numpy as np


def plain_values(meta: dict | None) -> dict:
    """The display settings with NumPy values as Python ones, which JSON can hold."""
    return {k: v.tolist() if isinstance(v, (np.generic, np.ndarray)) else v
            for k, v in (meta or {}).items()}


def as_layer(arr, meta: dict | None, width: int, height: int):
    """Return ``(array, meta, exact)`` for a layer of a source of ``width`` x ``height``.

    ``arr`` has the shape (height, width), or (height, width, channels) with 1, 3, or 4
    channels. A 2D array without a mode is intensity, and limits that are missing or not
    finite are taken from its values. ``exact`` tells that float16, which is what the
    page gets to halve the transfer, is too coarse for this layer.

    float32 and 8-bit RGBA arrays are passed on without a copy. Two kinds of layers keep
    their values: integer labels with ``downsample`` "nearest" and no mode, because
    float32 merges ids above 16 million, and layers with a mode that only the host knows.
    """
    arr, meta = np.asarray(arr), plain_values(meta)
    mode = meta.get("mode")
    if mode not in (None, "intensity", "rgb"):
        return arr, meta, False
    if arr.dtype.kind not in "biuf":
        raise ValueError(f"an image cannot have the type {arr.dtype}")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2 and (mode == "intensity" or arr.ndim != 3 or arr.shape[2] not in (3, 4)):
        raise ValueError(f"the shape {arr.shape} is not (height, width)"
                         + ("" if mode == "intensity" else " or (height, width, 3 or 4)"))
    # The proportions count, not the size: a host may declare a source smaller than the
    # arrays it adds. Less than a pixel of difference comes from rounding such a size.
    h, w = arr.shape[:2]
    if abs(h * width - w * height) >= max(h, w, height, width):
        raise ValueError(f"{w} x {h} pixels does not fit a source of {width} x {height}")

    limits = {key: _finite(meta.pop(key, None)) for key in ("lo", "hi", "bit_max")}
    meta.update({key: value for key, value in limits.items() if value is not None})
    if arr.ndim == 2 and mode is None:
        if arr.dtype.kind in "iu" and meta.get("downsample") == "nearest":
            return arr.astype(arr.dtype.newbyteorder("="), copy=False), meta, False
        mode = "intensity"
    meta["mode"] = mode or "rgb"
    if mode == "intensity":
        given, arr = arr.dtype, arr.astype(np.float32, copy=False)
        lo, hi = limits["lo"], limits["hi"]
        if lo is None or hi is None:
            low, high = (0.0, 1.0) if given == bool else _finite_range(arr)
            if lo is None:
                lo = low if hi is None or low < hi else hi - 1
            if hi is None:
                hi = high if high > lo else lo + 1
        meta["lo"], meta["hi"] = lo, hi
        return arr, meta, given != np.float32 and not _fits_float16(lo, hi)

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.dtype.kind == "f":
        arr = arr.astype(np.float32, copy=False)
    elif arr.dtype != np.uint8 or arr.shape[2] == 3:
        rgba = np.full((h, w, 4), 255, np.uint8)
        rgba[..., :3] = _as_8_bit(arr[..., :3])
        if arr.shape[2] == 4:
            rgba[..., 3] = _as_8_bit(arr[..., 3])
        arr = rgba
    return arr, meta, False


def _finite(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _finite_range(arr) -> tuple[float, float]:
    """The lowest and highest finite value, or 0 and 1 when there is none."""
    finite = np.isfinite(arr)
    if not finite.any():
        return 0.0, 1.0
    return (float(arr.min(where=finite, initial=np.inf)),
            float(arr.max(where=finite, initial=-np.inf)))


def _fits_float16(lo: float, hi: float) -> bool:
    """Whether float16 has at least 256 steps between the limits. It ends at 65504, which
    is close enough to the top of 16-bit data."""
    top = max(abs(lo), abs(hi))
    step = math.ldexp(1, max(math.frexp(top)[1] - 11, -24))     # float16 has 11 bits
    return top <= 65535 and hi - lo >= 256 * step


def _as_8_bit(values):
    """Integers up to 255 as they are, and a wider range scaled down to end at 255."""
    top = 1 if values.dtype == bool else max(255, int(values.max()))
    return np.rint(values.clip(0) * (255 / top)) if top != 255 else values.clip(0)
