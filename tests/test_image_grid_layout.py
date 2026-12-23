"""Where ``image_grid`` puts images, titles, and labels, and which options it takes.

The images differ in their gray value, which is read back from the tiles in the figure.
"""

from __future__ import annotations

import base64
import re

import imagecodecs
import numpy as np
import pytest

from ocdkit.plot import image_grid


def _image(gray, h=64, w=64):
    return np.full((h, w), gray, np.uint8)


A, B, C = _image(10), _image(20), _image(30)


def _boxes(fig):
    """``{gray value: (x, y, w, h)}`` for the tiles of a figure."""
    tiles = re.findall(r'data-bbox="([^"]+)" data-thumb-href="data:image/png;base64,([^"]+)"',
                       fig.to_string())
    return {int(imagecodecs.png_decode(base64.b64decode(data)).flat[0]):
            tuple(float(v) for v in box.split()) for box, data in tiles}


def _texts(fig):
    """``{text: (x, y)}`` for the titles and labels of a figure."""
    found = re.findall(r'<text x="([\d.-]+)" y="([\d.-]+)"[^>]*>(.*?)</text>', fig.to_string())
    return {re.sub("<[^>]+>", "", text): (float(x), float(y)) for x, y, text in found}


def _svg_cells(items, **kwargs):
    """``{gray value: (row, column)}`` in the SVG figure of a grid of 64 x 64 images."""
    boxes = _boxes(image_grid(items, **kwargs))
    return {gray: (round(y / 64), round(x / 64)) for gray, (x, y, _, _) in boxes.items()}


def _matplotlib_cells(items, **kwargs):
    fig, axes, (left, bottom, _, _) = image_grid(items, backend="matplotlib", return_axes=True,
                                                 **kwargs)
    column = {v: i for i, v in enumerate(sorted(set(np.round(left, 6))))}
    row = {v: i for i, v in enumerate(sorted(set(np.round(bottom, 6)), reverse=True))}
    return {int(ax.images[0].get_array().flat[0]): (row[round(y, 6)], column[round(x, 6)])
            for ax, x, y in zip(axes, left, bottom) if ax.images}


# ── rows and empty cells ──────────────────────────────────────────────

@pytest.mark.parametrize("cells", [_svg_cells, _matplotlib_cells], ids=["svg", "matplotlib"])
@pytest.mark.parametrize("items, ncol, expected", [
    pytest.param([[A], [B, C]], None, {10: (0, 0), 20: (1, 0), 30: (1, 1)}, id="short first row"),
    pytest.param([[A, B], [C]], None, {10: (0, 0), 20: (0, 1), 30: (1, 0)}, id="short last row"),
    pytest.param([[A, None], [B, C]], None, {10: (0, 0), 20: (1, 0), 30: (1, 1)}, id="gap at the end"),
    pytest.param([[None, A], [B, C]], None, {10: (0, 1), 20: (1, 0), 30: (1, 1)}, id="gap at the start"),
    pytest.param([[None, None], [A, B]], None, {10: (1, 0), 20: (1, 1)}, id="empty row"),
    pytest.param([[], [A, B]], None, {10: (1, 0), 20: (1, 1)}, id="row without cells"),
    pytest.param([A, None, B, C], 2, {10: (0, 0), 20: (1, 0), 30: (1, 1)}, id="flat list with a gap"),
    pytest.param([[A], [B, C]], 2, {10: (0, 0), 20: (1, 0), 30: (1, 1)}, id="ncol of the longest row"),
    pytest.param([[A, B, C]], 2, {10: (0, 0), 20: (0, 1), 30: (1, 0)}, id="another ncol cuts anew"),
])
def test_each_image_stays_in_its_cell(cells, items, ncol, expected):
    assert cells(items, ncol=ncol) == expected


def test_empty_cell_is_as_wide_as_its_column():
    wide = _image(20, w=160)
    boxes = _boxes(image_grid([[None, A], [wide, C]]))
    assert boxes[10][0] == boxes[30][0] > 160


@pytest.mark.parametrize("options", [{}, {"link_axes": True}], ids=["plain", "linked"])
def test_an_empty_cell_gets_no_tile_and_no_frame(options):
    svg = image_grid([[A, None], [B, C]], outline=True, outline_color="#123456", **options).to_string()
    assert svg.count('class="fig-tile"') == svg.count("#123456") == 3


def test_matplotlib_frames_the_images_but_not_the_empty_cell():
    fig, axes, _ = image_grid([[A, None], [B, C]], backend="matplotlib", return_axes=True,
                              outline=True, facecolor="white")
    framed = [any(s.get_visible() for s in ax.spines.values()) for ax in axes]
    assert framed == [bool(ax.images) for ax in axes] == [True, False, True, True]
    assert fig.get_facecolor() == (1, 1, 1, 1)


def test_flat_list_is_laid_out_as_before():
    fig = image_grid([_image(v) for v in range(1, 6)], ncol=3)
    x, y = (1.0, 66.5, 132.0), (1.0, 66.5)
    assert _boxes(fig) == {v + 1: (x[v % 3], y[v // 3], 64.0, 64.0) for v in range(5)}
    assert 'width="788" height="526" viewBox="0 0 197 131.50"' in fig.to_string()


# ── titles and labels ─────────────────────────────────────────────────

def test_titles_and_cell_labels_are_shown_together():
    fig = image_grid([[A, B], [C, None]], plot_labels=[["a", "b"], ["c", None]],
                     column_titles=["ColA", r"$\gamma=1$"], row_titles=["Row1", "Row2"])
    texts, boxes = _texts(fig), _boxes(fig)
    assert set(texts) == {"a", "b", "c", "ColA", "γ = 1", "Row1", "Row2"}
    for title, gray in (("ColA", 10), ("γ = 1", 20)):       # centered above the first row
        x, y, w, _ = boxes[gray]
        assert texts[title][0] == pytest.approx(x + w / 2, abs=0.01)
        assert 0 < texts[title][1] < y
    for title, gray in (("Row1", 10), ("Row2", 30)):        # to the left of the first column
        x, y, _, h = boxes[gray]
        assert 0 < texts[title][0] < x
        assert texts[title][1] == pytest.approx(y + h / 2, abs=0.01)


def test_labels_above_the_images_have_room():
    fig = image_grid([[A], [B]], plot_labels=["a", "b"], lpos="above_middle", column_titles=["two\nlines"])
    y = {text: y for text, (_, y) in _texts(fig).items()}
    line = y["lines"] - y["two"]        # height of a line of text
    (_, top, _, _), (_, below, _, _) = _boxes(fig)[10], _boxes(fig)[20]
    assert 0 < line <= y["two"]
    assert y["a"] - y["lines"] >= line
    assert y["a"] < top
    assert top + 64 + 0.9 * line < y["b"] < below
    assert re.findall(r'fill="(\w+)"[^>]*>[ab]</text>', fig.to_string()) == ["currentColor"] * 2


def test_titles_do_not_need_an_image_in_the_first_cell():
    texts = _texts(image_grid([[None, A], [B, C]], column_titles=["x", "y"], row_titles=["r", "s"]))
    assert set(texts) == {"x", "y", "r", "s"}


@pytest.mark.parametrize("facecolor, expected", [
    (None, "currentColor"), ("none", "currentColor"), ("k", "#ffffff"), ("white", "#000000")])
def test_titles_are_readable_on_the_figure_background(facecolor, expected):
    svg = image_grid([A], column_titles=["x"], facecolor=facecolor).to_string()
    assert re.search(r'<text [^>]*fill="([^"]+)"[^>]*>x</text>', svg)[1] == expected


@pytest.mark.parametrize("labels", [
    pytest.param(["a", "b", "c"], id="flat, in the order of the images"),
    pytest.param([["a"], ["b", "c"]], id="rows like the images"),
    pytest.param([["a", None], ["b", "c"]], id="filled up rows"),
])
def test_labels_stay_with_their_images(labels):
    fig = image_grid([[A], [B, C]], plot_labels=labels)
    texts, boxes = _texts(fig), _boxes(fig)
    for label, gray in (("a", 10), ("b", 20), ("c", 30)):
        x, y, w, h = boxes[gray]
        assert texts[label][0] == pytest.approx(x + w / 2, abs=0.01)
        assert y < texts[label][1] < y + h


def test_a_label_for_an_empty_cell_is_shown_there():
    fig = image_grid([[A, None], [B, C]], plot_labels=[["a", "not imaged"], ["b", "c"]])
    x, _, w, _ = _boxes(fig)[30]
    y = _boxes(fig)[10][1]
    assert _texts(fig)["not imaged"] == pytest.approx((x + w / 2, y + 3), abs=0.01)


# ── what the function takes ───────────────────────────────────────────

class _Scene:
    rgb = np.dstack([A] * 3)


@pytest.mark.parametrize("image", [
    pytest.param(A, id="gray"),
    pytest.param(np.dstack([A] * 3), id="color"),
    pytest.param({"labels": np.eye(8, dtype=int)}, id="label tile"),
    pytest.param(_Scene(), id="scene"),
])
def test_one_image_needs_no_list(image):
    alone, listed = (re.sub(r"http://[^\"]+/attach/\w+", "", image_grid(items).to_string())
                     for items in (image, [image]))
    assert alone == listed


def test_a_stack_of_images_is_a_list_of_images():
    assert _svg_cells(np.stack([A, B, C]), ncol=2) == {10: (0, 0), 20: (0, 1), 30: (1, 0)}


def test_misspelled_options_are_named():
    with pytest.raises(TypeError, match="figzise.*fontsise"):
        image_grid([A], figzise=3, fontsise=20)


def test_matplotlib_options_say_which_backend_they_need():
    with pytest.raises(TypeError, match="padding.*backend='matplotlib'"):
        image_grid([A], padding=0.1)
    assert image_grid([A], padding=0.1, backend="matplotlib", return_axes=True)[1]


@pytest.mark.parametrize("backend", ["svg", "matplotlib"])
@pytest.mark.parametrize("items", [[], [[]], [None]], ids=["empty", "empty row", "only a gap"])
def test_a_grid_without_images_says_so(backend, items):
    with pytest.raises(ValueError, match="empty"):
        image_grid(items, backend=backend)
