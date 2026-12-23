"""Write the color maps of the browser code, taken from the ``cmap`` package.

Figures and the viewer read one table, in ``src/ocdkit/plot/web/hdr_colormap.js``.
To add a map, put its name in ``NAMES`` and run this file.
"""

import re
from pathlib import Path

import cmap
import numpy as np

TABLE = Path(__file__).resolve().parents[1] / "src" / "ocdkit" / "plot" / "web" / "hdr_colormap.js"
NAMES = ("viridis", "magma", "plasma", "inferno", "cividis", "turbo", "gist_ncar", "hot")
COLORS = 256    # as many as the lookup tables have entries


def packed(name):
    """The colors of a map from end to end, six hex digits each."""
    rgb = np.asarray(cmap.Colormap(name)(np.linspace(0, 1, COLORS)))[:, :3]
    return np.round(rgb * 255).astype(np.uint8).tobytes().hex()


def main():
    rows = "".join(f"    {name}: '{packed(name)}',\n" for name in NAMES)
    text = TABLE.read_text(encoding="utf-8")
    text, found = re.subn(r"(// <colormaps>[^\n]*\n[^\n]*\{\n).*?(  \};\n  // </colormaps>)",
                          lambda m: m[1] + rows + m[2], text, flags=re.S)
    if found != 1:
        raise SystemExit(f"{TABLE}: expected one table between the markers, found {found}")
    TABLE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
