"""Built-in reference plugin: skimage threshold + connected components.

Ships with ocdkit so the viewer is usable out of the box and so the plugin
contract has a tested reference implementation.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .base import SegmentationPlugin, WidgetSpec

_METHODS = ("otsu", "li", "yen", "triangle", "mean", "minimum", "manual")

# Icons (24 x 24 SVG) that give this pane the host panes' layout: the pane icon
# in the corner also labels the Method row beside it, and each row below is
# labeled by its icon (the label moves to the tooltip).
# detection: focus brackets around a cell
_ICON_PANE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 8.5V5a1 1 0 0 1 1-1h3.5M15.5 4H19a1 1 0 0 1 1 1v3.5M20 15.5V19a1 1 0 0 1-1 1h-3.5M8.5 20H5a1 1 0 0 1-1-1v-3.5"/><ellipse cx="12" cy="12" rx="4.2" ry="3.2" transform="rotate(-30 12 12)" fill="currentColor" fill-opacity="0.3"/></svg>'
# the manual cutoff: an intensity profile and the cutoff line
_ICON_CUTOFF = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 18c2 0 2.5-11 4.5-11s2.5 11 4.5 11 2-7 4-7 2.5 7 6 7"/><path d="M2.5 12h19" stroke-dasharray="2 2"/></svg>'
# invert: the Image pane's invert glyph (Material Design Icons "invert-colors", Apache 2.0)
_ICON_INVERT = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12,19.58V19.58C10.4,19.58 8.89,18.96 7.76,17.83C6.62,16.69 6,15.19 6,13.58C6,12 6.62,10.47 7.76,9.34L12,5.1M17.66,7.93L12,2.27V2.27L6.34,7.93C3.22,11.05 3.22,16.12 6.34,19.24C7.9,20.8 9.95,21.58 12,21.58C14.05,21.58 16.1,20.8 17.66,19.24C20.78,16.12 20.78,11.05 17.66,7.93Z"/></svg>'
# minimum object size: a cell's diameter, measured
_ICON_MIN_SIZE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="8.5"/><path d="M8.2 15.8 15.8 8.2"/><path d="M8 12.6v3.6h3.6M16 11.4V7.8h-3.6"/></svg>'


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        # Simple mean over channels; viewer hands us uint8 already.
        return image.mean(axis=-1).astype(image.dtype)
    raise ValueError(f"threshold plugin expects 2D or 3D image, got ndim={image.ndim}")


def _run(image: np.ndarray, params: Mapping[str, Any]) -> np.ndarray:
    from skimage import filters, measure, morphology

    gray = _to_grayscale(image)
    method = str(params.get("method", "otsu"))

    if method == "manual":
        cutoff = float(params.get("threshold", 0.5)) * 255.0
    else:
        fn = {
            "otsu": filters.threshold_otsu,
            "li": filters.threshold_li,
            "yen": filters.threshold_yen,
            "triangle": filters.threshold_triangle,
            "mean": filters.threshold_mean,
            "minimum": filters.threshold_minimum,
        }[method]
        cutoff = float(fn(gray))

    binary = gray > cutoff
    if bool(params.get("invert", False)):
        binary = ~binary

    min_size = int(params.get("min_size", 20))
    if min_size > 0:
        binary = morphology.remove_small_objects(binary, min_size=min_size)

    return measure.label(binary, connectivity=2).astype(np.int32)


plugin = SegmentationPlugin(
    name="threshold",
    version="0.1.0",
    description="Classical threshold + connected components (skimage).",
    homepage="https://scikit-image.org/docs/stable/api/skimage.filters.html",
    widgets=[
        WidgetSpec(
            name="method",
            label="Method",
            kind="dropdown",
            default="otsu",
            choices=_METHODS,
            help="Automatic threshold selector, or 'manual' to set a cutoff by hand.",
            group="Detection",
        ),
        WidgetSpec(
            name="threshold",
            label="cutoff",
            kind="slider",
            default=0.5,
            min=0.0,
            max=1.0,
            step=0.01,
            help="Pixel cutoff (0–1, relative to full uint8 range). Used when method = manual.",
            icon=_ICON_CUTOFF,
            group="Detection",
            visible_when={"method": "manual"},
        ),
        WidgetSpec(
            name="invert",
            label="Invert",
            kind="toggle",
            default=False,
            help="Swap foreground/background polarity.",
            icon=_ICON_INVERT,
            group="Detection",
        ),
        WidgetSpec(
            name="min_size",
            label="Min object size (px)",
            kind="slider_log",
            default=20,
            min=1,
            max=10000,
            help="Drop connected components smaller than this area (log scale).",
            icon=_ICON_MIN_SIZE,
            group="Filtering",
        ),
    ],
    run=_run,
    icon=_ICON_PANE,
    title="Detection",
)
