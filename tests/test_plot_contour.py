"""Tests for ocdkit.plot.contour — vector contour rendering."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from ocdkit.plot.contour import (
    cells_to_polygons, cells_to_webgpu_mesh, vector_contours, vector_contours_marching,
)
from ocdkit.plot.linked_cell import emit_linked_cell
from ocdkit.plot.svg import SVG


class TestVectorContours:
    def _make_mask(self):
        """Simple 2-cell mask."""
        mask = np.zeros((32, 32), dtype=np.int32)
        mask[5:15, 5:15] = 1
        mask[18:28, 18:28] = 2
        return mask

    def test_basic(self):
        mask = self._make_mask()
        fig = Figure(figsize=(4, 4))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.imshow(mask)
        vector_contours(fig, ax, mask)
        # Should have added patch collections
        assert len(ax.collections) > 0

    def test_single_cell(self):
        mask = np.zeros((16, 16), dtype=np.int32)
        mask[4:12, 4:12] = 1
        fig = Figure(figsize=(4, 4))
        canvas = FigureCanvas(fig)
        ax = fig.add_subplot(111)
        ax.imshow(mask)
        vector_contours(fig, ax, mask)
        assert len(ax.collections) > 0

    def test_multiple_axes(self):
        mask = self._make_mask()
        fig = Figure(figsize=(8, 4))
        canvas = FigureCanvas(fig)
        ax1 = fig.add_subplot(121)
        ax2 = fig.add_subplot(122)
        ax1.imshow(mask)
        ax2.imshow(mask)
        vector_contours(fig, [ax1, ax2], mask)
        assert len(ax1.collections) > 0
        assert len(ax2.collections) > 0


def _split_mask():
    """Label 1 in two pieces, the second one with a hole."""
    mask = np.zeros((12, 20), dtype=np.int32)
    mask[2:6, 2:6] = 1
    mask[2:9, 10:18] = 1
    mask[4:6, 12:15] = 0
    return mask


def _signed_area(loop):
    x, y = np.asarray(loop, np.float64).T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _axes(n=1, size=(120, 80)):
    fig = Figure(figsize=(4, 4))
    FigureCanvas(fig)
    axes = [fig.add_subplot(1, n, i + 1) for i in range(n)]
    for ax in axes:
        ax.imshow(np.zeros(size))
    return fig, axes


class TestCellLoops:
    def test_ordinary_cells_keep_their_vertices(self):
        # Outlines of touching cells, each in one piece and without holes, saved
        # before loops were traced one by one.
        ref = np.load(Path(__file__).parent / "fixtures" / "contours_ordinary_cells.npz")
        for key, kw in (("raw", dict(smooth_sigma=0)),
                        ("smooth", dict(x_offset=0.5, y_offset=0.5, offset=0.25))):
            polys = cells_to_polygons(ref["mask"], return_labels=True, **kw)
            assert [lab for lab, _, _ in polys] == ref["labels"].tolist()
            assert [len(v) for _, v, _ in polys] == ref["counts"].tolist()
            verts = np.concatenate([v for _, v, _ in polys])
            if key == "raw":
                np.testing.assert_array_equal(verts, ref[key])
            else:
                np.testing.assert_allclose(verts, ref[key], atol=1e-4)

    def test_mask_of_one_pixel_cells(self, tmp_path):
        # In a child process with bounds checking: an overrun is an error there
        # and not a crash of the test run. The empty cache folder makes numba
        # compile again, because it ignores the setting for cached functions.
        code = (
            "import numpy as np\n"
            "from ocdkit.plot.contour import cells_to_polygons\n"
            "p = cells_to_polygons(np.arange(1, 4097).reshape(64, 64), smooth_sigma=0)\n"
            "print(len(p), sum(len(v) for v, _ in p))\n")
        env = dict(os.environ, NUMBA_BOUNDSCHECK="1", NUMBA_CACHE_DIR=str(tmp_path),
                   PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        run = subprocess.run([sys.executable, "-c", code], env=env, text=True,
                             capture_output=True, timeout=300)
        assert run.returncode == 0, run.stderr[-2000:]
        assert run.stdout.split() == ["4096", "16384"]

    def test_every_piece_and_hole(self):
        polys = cells_to_polygons(_split_mask(), smooth_sigma=0, return_labels=True)
        assert [lab for lab, _, _ in polys] == [1, 1, 1]
        # A hole runs the other way round, so all loops filled as one path leave it open.
        assert [_signed_area(v) for _, v, _ in polys] == [16, 56, -6]
        assert [v.min(0).tolist() for _, v, _ in polys] == [[1.5, 1.5], [9.5, 1.5], [11.5, 3.5]]

    def test_hole_that_starts_at_a_corner_it_passes_twice(self):
        # Two hole pixels that touch at a corner share one loop, and it starts there.
        mask = np.ones((4, 4), dtype=np.uint8)
        mask[1, 2] = mask[2, 1] = 0
        loops = [v for v, _ in cells_to_polygons(mask, smooth_sigma=0)]
        assert [len(v) for v in loops] == [16, 8]
        assert [_signed_area(v) for v in loops] == [16, -2]

    def test_large_label_ids(self):
        mask = np.zeros((40, 40), dtype=np.int64)
        mask[4:12, 4:12] = 1
        mask[20:30, 15:33] = 2
        small = cells_to_polygons(mask, colors={1: "g", 2: "b"}, return_labels=True)
        ids = np.array([0, 20_000_000, 5_000_000_000])
        large = cells_to_polygons(ids[mask], colors={int(ids[1]): "g", int(ids[2]): "b"},
                                  return_labels=True)
        assert [p[0] for p in large] == ids[1:].tolist()
        for (_, v0, c0), (_, v1, c1) in zip(small, large, strict=True):
            np.testing.assert_array_equal(v0, v1)
            np.testing.assert_array_equal(c0, c1)
        mesh = cells_to_webgpu_mesh(ids[mask])
        assert mesh.labels.tolist() == ids.tolist()
        assert len(mesh.color_lut) == 3 and set(mesh.cell_ids.tolist()) == {1, 2}

    @pytest.mark.parametrize("colors, expected", [
        ({}, ["white", "white"]),
        (None, ["white", "white"]),
        ("c", ["c", "c"]),
        ({3: "g"}, ["g", "white"]),
        ({"b": [7], "g": np.array([3, 4])}, ["g", "b"]),
        (["k", "k", "k", "y"], ["y", "white"]),
        (np.eye(8)[:, :3], ["#000000", "#000000"]),
        (lambda lab: {3: "m", 7: "c"}[lab], ["m", "c"]),
    ])
    def test_color_forms(self, colors, expected):
        mask = np.zeros((10, 20), dtype=np.uint16)
        mask[2:6, 2:6] = 3
        mask[2:6, 10:16] = 7
        polys = cells_to_polygons(mask, colors=colors, default_color="white")
        assert [tuple(c) for _, c in polys] == [to_rgba(c) for c in expected]


class TestMarchingContours:
    @pytest.mark.parametrize("fill", [False, True])
    def test_list_of_axes(self, fill):
        fig, axes = _axes(2)
        vector_contours_marching(fig, axes, _split_mask(), fill=fill)
        for ax in axes:
            assert len(ax.collections[-1].get_paths()) == 1

    def test_fill_leaves_holes_open(self):
        mask = np.zeros((80, 120), dtype=np.int32)
        mask[10:30, 10:30] = 1           # first piece
        mask[10:70, 40:110] = 1          # second piece ...
        mask[25:55, 60:90] = 0           # ... with a hole ...
        mask[35:45, 70:80] = 2           # ... and another cell in it
        fig = Figure(figsize=(1.2, 0.8), dpi=100)
        canvas = FigureCanvas(fig)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(np.zeros((80, 120)), cmap="gray")
        vector_contours_marching(fig, ax, mask, fill=True, edge=False, colors={1: "r", 2: "b"})
        canvas.draw()
        rgb = np.asarray(canvas.buffer_rgba())[..., :3]
        assert rgb[20, 20].tolist() == [255, 0, 0]
        assert rgb[62, 50].tolist() == [255, 0, 0]
        assert rgb[30, 65].tolist() == [0, 0, 0]
        assert rgb[40, 75].tolist() == [0, 0, 255]

    def test_mesh_outlines_every_loop(self):
        mesh = cells_to_webgpu_mesh(_split_mask())
        n = sum(len(v) for v, _ in cells_to_polygons(_split_mask(), smooth_sigma=0))
        assert len(mesh.outline_indices) == 2 * n
        assert set(mesh.cell_ids.tolist()) == {1}


def test_linked_figure_fills_leave_holes_open():
    svg = SVG(20, 12)
    polys = cells_to_polygons(_split_mask(), smooth_sigma=0, colors={1: "r"})
    tile = SimpleNamespace(x0=0, y0=0, x1=20, y1=12, label="Masks", has_content=True)
    emit_linked_cell(svg, 0, tile, dict(tiles=[tile], tile_urls=["x"], raster_w=20, raster_h=12,
                                        roi_str="0 0 20 12", outline_scale=1.0, polys=polys),
                     0, False, "filled", 1)
    paths = re.findall(r'<path d="([^"]+)" fill="rgba\(255,0,0,1.000\)"/>', svg.parts[-1])
    assert len(paths) == 1 and paths[0].count("M") == 3
