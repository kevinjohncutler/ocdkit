"""A cell in several pieces has one color in a linked figure."""
import numpy as np
import pytest

pytest.importorskip("ncolor")

from ocdkit.plot import contour, linked_cell


def test_a_cell_in_pieces_is_drawn_in_one_color(monkeypatch):
    given = {}
    monkeypatch.setattr(contour, "cells_to_polygons", lambda seg, colors, **_: given.update(colors) or [])
    for seed in range(4):
        blocks = np.random.default_rng(seed).integers(1, 12, (8, 8))
        given.clear()
        linked_cell.build_outline_defs(np.kron(blocks, np.ones((6, 6), int)), 1.0, seg_overlay_mode="filled")
        cells = [label for members in given.values() for label in members]
        assert sorted(cells) == np.unique(blocks).tolist()
