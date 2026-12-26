"""Label formatting via the ``ncolor`` package, shared by every plugin, and colors
for the cells of a volume.

The page colors 2D masks itself (``web/js/ncolor.js``).
"""

from __future__ import annotations

import inspect
from itertools import count
from typing import Iterable, Mapping

import numpy as np


def format_labels(mask: np.ndarray, *, clean: bool = False, min_area: int = 1) -> np.ndarray:
    """Renumber a label mask to be consecutive (1..N).

    Returns int32 by convention. Raises ``RuntimeError`` if ``ncolor`` is
    unavailable.
    """
    try:
        import ncolor
    except ImportError as exc:
        raise RuntimeError("ncolor package is required for format_labels") from exc
    return ncolor.format_labels(
        mask, clean=clean, min_area=min_area, despur=False, verbose=False
    )


def color_labels(labels: np.ndarray, **options) -> np.ndarray:
    """``ncolor.label`` with one color per label, also for a label in several pieces.

    ncolor before 2.5 always does that and has no ``split`` option.
    """
    import ncolor
    if "split" in inspect.signature(ncolor.label).parameters:
        options["split"] = False
    return np.asarray(ncolor.label(labels, **options))


def color_new_cells(labels: np.ndarray, new: Iterable[int],
                    groups: Mapping[int, int]) -> dict[int, int]:
    """Give each cell in ``new`` a color group, and keep ``groups`` for the others.

    In the order of their labels, new cells get the smallest group that no cell
    touching them in ``labels`` has.
    """
    touching: dict[int, set[int]] = {int(label): set() for label in new if label}
    for axis in range(labels.ndim):
        along = np.moveaxis(labels, axis, 0)
        a, b = along[:-1], along[1:]
        edge = (a != b) & (a > 0) & (b > 0)
        pairs = np.unique(a[edge].astype(np.uint64) << np.uint64(32) | b[edge].astype(np.uint64))
        for pair in pairs.tolist():
            one, two = pair >> 32, pair & 0xFFFFFFFF
            if one in touching:
                touching[one].add(two)
            if two in touching:
                touching[two].add(one)
    colored = {label: group for label, group in groups.items() if label not in touching}
    for label in sorted(touching):
        used = {colored.get(other) for other in touching[label]}
        colored[label] = next(group for group in count(1) if group not in used)
    return colored
