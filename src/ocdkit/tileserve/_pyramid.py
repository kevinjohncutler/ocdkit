"""Image pyramids for tiled / zoomable viewers.

A zoomable tile viewer keeps a coarse→fine pyramid of each layer so it can
upload a small display-sized level first and refine to full resolution on zoom.
Each level has half the size of the next finer one, rounded down, and covers the
whole image, so that nothing moves when a sharper level arrives. Two reductions:

- ``mode='mean'``: the area mean, which for even sizes is the mean of 2x2 pixels.
  Continuous data; a cell edge maps continuously ``sigma -> sigma/2`` at every
  level. Integers are rounded, and NaN pixels are left out of the mean.
- ``mode='nearest'``: the pixel at the center of the area. Label-like
  data (segmentation / ncolor) whose values must NOT blend across edges (an
  averaged group index is a meaningless in-between color).

``pyramid_dims`` gives the same level dimensions without the data, so a viewer
can lay out tiles before any projection finishes.
"""
from __future__ import annotations

import numpy as np


def _halved_sum(a: np.ndarray, axis: int, dtype) -> np.ndarray:
    """Sums over ``n // 2`` equal parts of an axis of length ``n``. With odd ``n`` a
    part is a little more than two pixels long, and two parts share the pixel between
    them."""
    a = np.moveaxis(a, axis, 0)
    m, odd = divmod(len(a), 2)
    first, second, third = a[:2 * m:2], a[1:2 * m:2], a[2::2]
    if odd:
        start = (np.arange(m, dtype=dtype) / m).reshape(-1, *[1] * (a.ndim - 1))
        total = first * (1 - start)
        total += second
        total += third * (start + dtype.type(1 / m))
    else:
        total = np.add(first, second, dtype=dtype)
    return np.moveaxis(total, 0, axis)


def _halved_mean(a: np.ndarray) -> np.ndarray:
    work = np.result_type(a.dtype, np.float32)

    def total(x):
        return _halved_sum(_halved_sum(x, 0, work), 1, work)

    h, w = a.shape[:2]
    mean = total(a)
    mean *= (h // 2) * (w // 2) / (h * w)
    if np.isnan(mean.sum()):
        there = ~np.isnan(a)
        with np.errstate(invalid="ignore"):              # 0 / 0 where all are missing
            mean = total(np.where(there, a, 0)) / total(there)
    if a.dtype.kind in "iu":
        np.rint(mean, out=mean)
    return mean.astype(a.dtype, copy=False)


def _centers(n: int, m: int) -> np.ndarray:
    """The pixel at the center of each of ``m`` equal parts of ``n`` pixels."""
    return (2 * np.arange(m) + 1) * n // (2 * m)


def image_pyramid(arr: np.ndarray, n_levels: int = 5, mode: str = "mean"):
    """Coarsest→finest pyramid ``[(lh, lw, ndarray), ...]``; finest level is
    ``arr`` itself (no copy). ``arr`` is ``(H, W)`` or ``(H, W, C)``; dtype is
    preserved. ``mode`` is ``'mean'`` (default) or ``'nearest'`` (see module
    docstring)."""
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    levels = [(h, w, arr)]                      # finest first; reversed below
    for lh, lw in reversed(pyramid_dims(h, w, n_levels)[:-1]):
        if mode == "nearest":
            level = arr[_centers(h, lh)[:, None], _centers(w, lw)]
        else:
            level = _halved_mean(levels[-1][2])
        levels.append((lh, lw, level))
    levels.reverse()                            # coarsest -> finest
    return levels


def pyramid_dims(h: int, w: int, n_levels: int = 5):
    """Deterministic ``[(lh, lw), ...]`` coarse→fine sizes of the levels of
    :func:`image_pyramid`, computable without the data."""
    nl = 1
    while (h >> nl) >= 1 and (w >> nl) >= 1 and nl < n_levels:
        nl += 1
    nl = max(1, min(n_levels, nl))
    dims = [(h, w)]
    ch, cw = h, w
    for _ in range(nl - 1):
        ch, cw = ch // 2, cw // 2
        dims.append((ch, cw))
    dims.reverse()
    return dims
