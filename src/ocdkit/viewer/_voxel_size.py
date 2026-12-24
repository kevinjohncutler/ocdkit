"""The voxel size stated in a volume's file, so that 3D can show its true proportions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree

# OME length units in micrometers (the micro sign, and the Greek letter some writers use)
_MICROMETERS = {"m": 1e6, "cm": 1e4, "mm": 1e3, "\u00b5m": 1.0, "\u03bcm": 1.0, "nm": 1e-3,
                "\u00c5": 1e-4, "pm": 1e-6, "in": 25400.0}
_MAX_RATIO = 100.0          # a voxel longer than this many times its width is a mistake in the file


def voxel_size(path: Optional[Path]) -> Optional[list[float]]:
    """``[z, y, x]`` size of a voxel, all in one unit, of the volume in the TIFF file at
    ``path``. None when the file does not say, or says something absurd, and for a
    time-lapse, which opens as a volume too (a z step says nothing about its frames).
    """
    if path is None or path.suffix.lower() not in (".tif", ".tiff"):
        return None
    import tifffile
    try:
        with tifffile.TiffFile(path) as tif:
            frames, size = _ome(tif) if tif.is_ome else _imagej(tif)
    except Exception:       # a part is missing or unreadable: the volume opens without it
        return None
    if frames > 1 or not all(0 < s < math.inf for s in size) or max(size) > _MAX_RATIO * min(size):
        return None
    return size


def _ome(tif) -> tuple[int, list[float]]:
    pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
    return int(pixels.get("SizeT")), [
        float(pixels.get(f"PhysicalSize{axis}")) * _MICROMETERS[pixels.get(f"PhysicalSize{axis}Unit", "\u00b5m")]
        for axis in "ZYX"]


def _imagej(tif) -> tuple[int, list[float]]:
    meta, tags = tif.imagej_metadata, tif.pages[0].tags
    size = [abs(meta["spacing"])]                                # (negative: taken downward)
    for axis in "YX":
        pixels, length = tags[f"{axis}Resolution"].value         # (pixels per unit of length)
        if pixels == length == 1:
            raise ValueError("no pixel size")                    # (1/1 is what writers fill in then)
        size.append(length / pixels)
    return meta.get("frames", 1), size
