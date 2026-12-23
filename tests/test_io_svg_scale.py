"""Tests for ocdkit.io.svg_scale: an SVG that is prepared for PowerPoint looks the same as before."""
import io
import os
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from lxml import etree  # noqa: E402

from ocdkit.io import SvgFigure, figs_to_deck  # noqa: E402
from ocdkit.io.svg_scale import _bake_svg_96dpi  # noqa: E402

FONT = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")


def _svg(body, root='viewBox="0 0 100 100"', size='width="3in" height="3in"'):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {size} {root}>'
            f"{body}</svg>")


def _draw(svg, height):
    """The SVG on white, at 400 pixels wide whatever its own size is."""
    resvg_py = pytest.importorskip("resvg_py")
    root = etree.fromstring(svg)
    root.set("width", "400")
    root.set("height", str(height))
    png = resvg_py.svg_to_bytes(svg_string=etree.tostring(root, encoding="unicode"), dpi=96, background="#ffffff",
                                skip_system_fonts=True, font_files=[FONT], font_family="DejaVu Sans")
    return mpimg.imread(io.BytesIO(bytes(png)))[..., :3]


def _view_box(svg):
    return [float(v) for v in etree.fromstring(svg).get("viewBox").replace(",", " ").split()]


def _assert_same_picture(before, after):
    _, _, w, h = _view_box(before)
    height = round(400 * h / w)
    before, after = _draw(before, height), _draw(after, height)
    assert np.ptp(before) > 0.5                                 # there is something to see
    # An edge can move by a quarter of a pixel, which is one step of the renderer.
    changed = np.abs(before - after).max(axis=-1) > 0.3
    assert changed.mean() < 0.002


DRAWINGS = {
    # paths and shapes
    "shapes": '<rect x="5" y="5" width="30" height="20" rx="5"/><circle cx="60" cy="20" r="12"/>'
              '<ellipse cx="50" cy="60" rx="30" ry="10"/><polygon points="5,95 20-3 35,95"/>',
    "arc": '<path d="M20 50 A30 30 0 1 1 80 50 A30 30 0 0 1 20 50 Z"/>',
    "tilted relative arcs": '<path d="M20 50a30 12 30 1 1 40 10 20 9 -50 0 1 -30-20z"/>',
    "arc flags without spaces": '<path d="M20 50a30 30 0 1130 5.5.5 0 01-9 9z"/>',
    "numbers without spaces": '<path d="M10-5L50.5.5 20,90z"/>',
    "exponents": '<path d="M1e1 1e1L9.0e+1 10 5E1 900e-1z"/>',
    # coordinate systems
    "view box origin": ('<rect x="20" y="20" width="50" height="50"/>', 'viewBox="10 10 100 100"'),
    "negative origin and commas": ('<circle r="30"/>', 'viewBox="-50,-50,100,100"'),
    "matrix": '<rect transform="matrix(1 0 .3 1 20 40)" width="50" height="50"/>',
    "translate, scale, and rotate": '<g transform="translate(10,20) scale(.5)"><rect transform="rotate(30 40 40)" '
                                    'x="20" y="20" width="60" height="30"/></g>',
    "one number, and none between": '<g transform="translate(30)"><rect transform="translate(20-5)" y="20" '
                                    'width="30" height="30"/></g>',
    "transform in a style": '<rect style="transform:translate(30px, 20px) rotate(10deg)" width="40" height="40"/>',
    "nested view box": '<svg x="10" y="20" width="80" height="50" viewBox="5 5 512 320"><rect x="40" y="40" '
                       'width="300" height="200"/><circle cx="450" cy="250" r="60" fill="red"/></svg>',
    "shared shape in a nested view box": '<defs><g id="s"><circle cx="99" cy="99" r="80"/></g></defs><svg x="10" '
                                         'y="10" width="60" height="60" viewBox="0 0 200 200"><use xlink:href="#s"/></svg>',
    "symbol": '<symbol id="s" viewBox="0 0 20 20"><circle cx="10" cy="10" r="9"/></symbol>'
              '<use xlink:href="#s" x="20" y="30" width="50" height="50"/>',
    # text
    "font size": '<text x="5" y="50" font-size="20">Hello</text>',
    "font size in pixels": '<text x="5" y="50" font-size="20px">Hello</text>',
    "font size in points": '<text x="5" y="50" font-size="15pt">Hello</text>',
    "font size in a style": '<text x="5" y="50" style="fill:red; font-size : 20px">Hello</text>',
    "font in a style": '<text x="5" y="50" style="font: italic 700 20px/1.5 \'DejaVu Sans\', sans-serif">Hello</text>',
    "font size in a rule": '<style>.a{font-size:20px} .b, .c{fill:red;font-size:30px}</style>'
                           '<text class="a" x="5" y="30">Hello</text><text class="b" x="5" y="70">Hello</text>',
    "font size on the root": ('<text x="5" y="50">Hello</text>', 'viewBox="0 0 100 100" font-size="25"'),
    "no font size": '<text x="5" y="50">Hello</text>',
    "size relative to another": '<g font-size="20"><text x="5" y="40">He<tspan font-size="50%" dy="1em">llo</tspan>'
                                '</text></g>',
    "position of each letter": '<text x="5 25 45 65 85" y="50,45 40" dy="0 10" font-size="20">Hello</text>',
    "letter spacing": '<text x="5" y="50" font-size="12" letter-spacing="6">Hello</text>',
    "text length": '<text x="5" y="50" font-size="12" textLength="80">Hello</text>',
    # lines
    "line width": '<path d="M10 50H90" stroke="red" stroke-width="10"/>',
    "line width in a style": '<path d="M10 50H90" stroke="red" style="stroke-width:10"/>',
    "line width in a rule": '<style type="text/css"><![CDATA[ path{stroke:red;stroke-width:10} ]]></style><path d="M10 50H90"/>',
    "no line width": '<path d="M10 20H90M10 40H90M10 60H90" stroke="red"/>',
    "dashes": '<path d="M10 40H90" stroke="red" stroke-width="9" stroke-dasharray="9 4" stroke-dashoffset="5"/>'
              '<path d="M10 70H90" stroke="red" style="stroke-width:9;stroke-dasharray:3,6;stroke-dashoffset:2px"/>',
    # sizes that are fractions of an object, and the same in user units
    "gradient": '<linearGradient id="g" x1="0" x2="1" gradientTransform="translate(.3)"><stop/><stop offset="1" '
                'stop-color="#fff"/></linearGradient><rect x="10" y="10" width="80" height="80" fill="url(#g)"/>',
    "gradient in user units": '<radialGradient id="g" cx="20" cy="50" r="30" fx="15" fy="50" gradientUnits="userSpaceOnUse" '
                              'gradientTransform="translate(30)"><stop/><stop offset="1" stop-color="#fff"/>'
                              '</radialGradient><rect x="10" y="10" width="80" height="80" fill="url(#g)"/>',
    "pattern": '<pattern id="p" width=".25" height=".25"><circle cx="6" cy="6" r="6"/></pattern>'
               '<rect x="10" y="10" width="80" height="80" fill="url(#p)"/>',
    "pattern in user units": '<pattern id="p" width="20" height="20" patternUnits="userSpaceOnUse" '
                             'patternTransform="translate(5 9)"><circle cx="6" cy="6" r="6"/></pattern>'
                             '<rect x="10" y="10" width="80" height="80" fill="url(#p)"/>',
    "clip path": '<clipPath id="c"><circle cx="50" cy="50" r="30"/></clipPath>'
                 '<rect width="100" height="100" clip-path="url(#c)"/>',
    "clip path in fractions": '<clipPath id="c" clipPathUnits="objectBoundingBox"><circle cx=".5" cy=".5" r=".3"/></clipPath>'
                              '<rect width="100" height="100" clip-path="url(#c)"/>',
    "mask": '<mask id="m" x="0" y="0" width=".7" height="1"><circle cx="50" cy="50" r="30" fill="#fff"/></mask>'
            '<rect width="100" height="100" mask="url(#m)"/>',
    "blur": '<filter id="f" x="-.5" y="-.5" width="2" height="2"><feOffset dx="9" dy="9"/><feGaussianBlur stdDeviation="5"/>'
            '</filter><rect x="30" y="30" width="40" height="40" filter="url(#f)"/>',
    "arrow head": '<marker id="m" markerWidth="4" markerHeight="4" refX="2" refY="2" orient="auto"><path d="M0 0L4 2 0 4z"/>'
                  '</marker><path d="M20 50H70" stroke="red" stroke-width="6" marker-end="url(#m)"/>',
    "arrow head in user units": '<marker id="m" markerUnits="userSpaceOnUse" viewBox="0 0 10 10" markerWidth="30" '
                                'markerHeight="30" refX="5" refY="5"><path d="M0 0L10 5 0 10z"/></marker>'
                                '<path d="M20 50H70" stroke="red" stroke-width="6" marker-end="url(#m)"/>',
    "percent": '<rect x="10%" y="20%" width="50%" height="30%"/>',
}


@pytest.mark.parametrize("name", DRAWINGS)
def test_drawing_stays_the_same(name):
    drawing = DRAWINGS[name]
    svg = _svg(*drawing) if isinstance(drawing, tuple) else _svg(drawing)
    scaled, aspect = _bake_svg_96dpi(svg.encode("utf-8"))
    assert aspect == 1 and _view_box(scaled)[2:] == [288, 288]
    _assert_same_picture(svg.encode("utf-8"), scaled)


@pytest.mark.parametrize("before, after", [
    ('d="M10-5L.5.5z"', 'd="M20 -10L1 1z"'),
    ('d="M1 2a3 4 30 0 1 5 6"', 'd="M1 2a3 4 30 0 1 5 6"'.replace("M1 2a3 4", "M2 4a6 8").replace("5 6", "10 12 ")),
    ('d="M1 2A3 4 30 015 6 7,8,9,1,0-1-2"', 'd="M2 4A6 8 30 0 1 10 12  14 16 9 1 0 -2 -4 "'),
    ('points="1,2 3-4"', 'points="2,4 6 -8"'),
    ('transform="rotate(30) rotate(30 4,5) skewX(7) matrix(1 0 0 1 2 3)"',
     'transform="rotate(30) rotate(30, 8, 10) skewX(7) matrix(1, 0, 0, 1, 4, 6)"'),
    ('font-size="1.2em"', 'font-size="1.2em"'),
    ('x="10%" dy=".35em"', 'x="10%" dy=".35em"'),
    ('x="1 2px 3mm"', 'x="2 4px 6mm"'),
    ('style="stroke-width:var(--w1, 2px);stroke-miterlimit:4;opacity:.5;font:700 5px/1.2 Font9"',
     'style="stroke-width:var(--w1, 4px);stroke-miterlimit:4;opacity:.5;font:700 10px/1.2 Font9"'),
    ('fill="#123456" opacity=".5" rotate="30" data-bbox="1 2 3 4" class="w10"',
     'fill="#123456" opacity=".5" rotate="30" data-bbox="1 2 3 4" class="w10"'),
])
def test_numbers(before, after):
    """At twice the size; lengths double, and everything that is not a length stays as it was."""
    svg = _svg(f"<path {before}/>", 'viewBox="0 0 96 48"', 'width="2in" height="1in"')
    scaled, aspect = _bake_svg_96dpi(svg.encode("utf-8"))
    assert aspect == 2
    assert f"<path {after}/>".encode() in scaled
    assert b'viewBox="0 0 192 96"' in scaled


def test_large_images_are_no_obstacle():
    """The XML reader stops at 10 MB in one attribute unless it is told to go on."""
    svg = _svg(f'<image width="9" height="9" xlink:href="data:image/png;base64,{"A" * 11_000_000}"/><path d="M1 1"/>',
               'viewBox="0 0 96 96"', 'width="2in" height="2in"')
    assert b'<path d="M2 2"/>' in _bake_svg_96dpi(svg.encode("utf-8"))[0]


def _matplotlib_svg(fonttype):
    with plt.rc_context({"svg.fonttype": fonttype}):
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.scatter(range(9), range(9), c=range(9), s=99)
        ax.plot(range(9), "--", lw=2)
        ax.hlines(4, 0, 8, lw=1)
        ax.imshow(np.eye(3), extent=(5, 8, 0, 3), aspect="auto")
        ax.set_title("5 \u00b5m title", rotation=5)
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg")
        plt.close(fig)
    return buffer.getvalue()


def _linked_cells():
    """image_grid writes each linked cell as an <svg viewBox> of its own."""
    from ocdkit.plot import image_grid
    images = [np.random.default_rng(i).integers(0, 255, (32, 48, 3), np.uint8) for i in range(2)]
    outline = np.array([[4, 4], [40, 6], [30, 28]], np.float32)
    fig = image_grid([images], link_axes=True, seg_polygons=[outline], seg_stroke="#ff0000", seg_stroke_width=2,
                     plot_labels=[["one", "two"]], raster_format="png")
    # The images are links to a local server, which the renderer cannot open. The thumbnails are in the file.
    for tile in fig.root.iterfind(".//{*}g[@data-thumb-href]"):
        tile.find("{*}svg[@class='ocd-linked-cell']/{*}g/{*}image").set("href", tile.get("data-thumb-href"))
    assert fig.to_string().count(' href="data:image/png') == 2
    return fig.to_string()


ROOT_STYLE = 'viewBox="0 0 100 100" style="{}font-size:25px; stroke-width:9"'.format
FIGURES = {
    "matplotlib shapes": lambda: _matplotlib_svg("path"),
    "matplotlib text": lambda: _matplotlib_svg("none"),
    "linked cells": _linked_cells,
    "arc": lambda: _svg(DRAWINGS["arc"]),
    "style on the root": lambda: _svg(DRAWINGS["no font size"] + DRAWINGS["no line width"], ROOT_STYLE("max-width:9px;background:red;")),
    "no view box": lambda: _svg(DRAWINGS["shapes"], "", 'width="5cm" height="150px"'),
}
EXPECTED = {
    "style on the root": lambda: _svg(DRAWINGS["no font size"] + DRAWINGS["no line width"], ROOT_STYLE("")),
    "no view box": lambda: _svg(DRAWINGS["shapes"], 'viewBox="0 0 188.976 150"'),
}


@pytest.mark.parametrize("name", FIGURES)
def test_slide_shows_the_figure(tmp_path, name):
    """PowerPoint draws the SVG in the file, not the picture that python-pptx put there."""
    pytest.importorskip("resvg_py")
    svg = FIGURES[name]()
    path = tmp_path / "deck.pptx"
    figs_to_deck([SvgFigure(svg)], str(path), verbose=False)
    with zipfile.ZipFile(path) as deck:
        [part] = [n for n in deck.namelist() if n.endswith(".svg")]
        embedded = deck.read(part)
    inches = etree.fromstring(embedded).get("width")
    assert inches.endswith("in") and abs(float(inches[:-2]) * 96 - _view_box(embedded)[2]) < 0.02
    _assert_same_picture(EXPECTED.get(name, lambda: svg)().encode("utf-8"), embedded)
