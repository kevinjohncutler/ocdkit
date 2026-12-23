"""Label formatting via the ``ncolor`` package, shared by every plugin.

The page colors 2D masks itself (``web/js/ncolor.js``).
"""

from __future__ import annotations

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
