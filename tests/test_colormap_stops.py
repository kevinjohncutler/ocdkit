"""The browser draws the color maps that Python draws, from one table."""

from __future__ import annotations

import re
from pathlib import Path

import cmap
import numpy as np
import pytest

from ocdkit.viewer import assets

NAMES = ("viridis", "magma", "plasma", "inferno", "cividis", "turbo", "gist_ncar", "hot")


def _table():
    """``{name: (n, 3) uint8 array}`` from the browser code."""
    text = assets.HDR_COLORMAP_JS.read_text(encoding="utf-8")
    block = re.search(r"// <colormaps>(.*?)// </colormaps>", text, re.S)
    assert block, "no color map table between the markers"
    return {name: np.frombuffer(bytes.fromhex(colors), np.uint8).reshape(-1, 3)
            for name, colors in re.findall(r"(\w+): '([0-9a-f]+)'", block[1])}


@pytest.mark.parametrize("name", NAMES)
def test_browser_colors_match_the_python_map(name):
    stops, t = _table()[name], np.linspace(0, 1, 256)
    shown = np.stack([np.interp(t, np.linspace(0, 1, len(stops)), stops[:, i]) for i in range(3)], -1)
    assert np.abs(shown - np.asarray(cmap.Colormap(name)(t))[:, :3] * 255).max() < 3


def test_there_is_one_table():
    package = Path(assets.__file__).parents[1]
    start_of_viridis = "440154"
    found = [p for p in package.rglob("*") if p.suffix in (".js", ".py", ".html")
             and not p.name.startswith("._")      # left by macOS on network drives
             and start_of_viridis in p.read_text(encoding="utf-8").lower()]
    assert found == [assets.HDR_COLORMAP_JS]


def test_the_viewer_loads_the_table_before_the_code_that_reads_it():
    names = [p.name for p in assets.JS_FILES]
    assert names.index("hdr_colormap.js") < names.index("colormap.js")
    assert [p.rsplit("/", 1)[1] for p in assets.JS_STATIC_PATHS] == names
