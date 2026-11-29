"""Volume painting by cell label (the shuffled / sequential coloring modes).

In N-color mode a stroke paints a color group and merges into touching cells of
that color. In the label modes the viewer shows cell labels, so a stroke must
write exactly the label chosen, with no color merge.
"""
import numpy as np
import pytest

pytest.importorskip("scipy")
tifffile = pytest.importorskip("tifffile")

from ocdkit.viewer.session import SESSION_MANAGER


def _state(tmp_path, shape=(12, 40, 40)):
    img = tmp_path / "vol.tif"
    tifffile.imwrite(str(img), (np.random.default_rng(0).random(shape) * 255).astype(np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, img)
    mv = np.zeros(shape, np.uint32)
    mv[:, 5:15, 5:15] = 1          # cells 1 and 2 touch
    mv[:, 5:15, 15:25] = 2
    mv[:, 25:35, 5:15] = 3         # cell 3 stands alone
    state.current_mask_volume = mv
    state.current_ncolor_volume = None
    state.label_group = None
    SESSION_MANAGER.ensure_ncolor(state)
    return state


def _footprint(shape, ys, xs):
    fp = np.zeros(shape[1:], bool)
    fp[ys, xs] = True
    return fp


def test_paint_sphere_label_writes_that_label_without_color_merge(tmp_path):
    state = _state(tmp_path)
    shape = state.current_mask_volume.shape
    g3 = state.label_group[3]
    # a stroke of label 1 starting inside cell 3 and leaving it
    fp = _footprint(shape, slice(28, 31), slice(10, 20))
    out = SESSION_MANAGER.paint_sphere(state, 6, 0, group=g3, radius=0, footprint=fp, label=1)
    mv = state.current_mask_volume
    assert out == 1
    assert (mv[6][fp] == 1).all()                         # exactly the label chosen
    assert (mv[6, 25:35, 5:10] == 3).all()                # the rest of cell 3 is untouched
    assert (mv[5, 28:31, 10:15] == 3).all()               # radius 0: only this slice
    assert state.label_group[3] == g3 and 3 in state.label_group


def test_paint_sphere_new_label_gets_a_non_conflicting_group(tmp_path):
    state = _state(tmp_path)
    shape = state.current_mask_volume.shape
    fp = _footprint(shape, slice(5, 15), slice(25, 30))   # touches cell 2 on its right
    SESSION_MANAGER.paint_sphere(state, 4, 0, group=1, radius=0, footprint=fp, label=9)
    assert (state.current_mask_volume[4][fp] == 9).all()
    SESSION_MANAGER.ensure_ncolor(state)
    g = state.label_group
    assert g[9] > 0 and g[9] != g[2]                      # colored apart from its neighbor


def test_paint_sphere_label_zero_erases_and_undo_restores(tmp_path):
    state = _state(tmp_path)
    shape = state.current_mask_volume.shape
    before = state.current_mask_volume.copy()
    fp = _footprint(shape, slice(6, 9), slice(6, 9))
    SESSION_MANAGER.paint_sphere(state, 3, 0, group=5, radius=2, footprint=fp, label=0)
    mv = state.current_mask_volume
    assert (mv[3][fp] == 0).all() and (mv[2][7, 7] == 0) and (mv[4][7, 7] == 0)   # a ball across slices
    assert SESSION_MANAGER.undo(state)
    assert np.array_equal(state.current_mask_volume, before)


def test_paint_sphere_group_mode_still_merges_by_color(tmp_path):
    state = _state(tmp_path)
    shape = state.current_mask_volume.shape
    g1 = state.label_group[1]
    fp = _footprint(shape, slice(15, 20), slice(8, 12))   # below cell 1, touching it
    out = SESSION_MANAGER.paint_sphere(state, 6, 0, group=g1, radius=0, footprint=fp)
    assert out == 1 and (state.current_mask_volume[6][fp] == 1).all()


def test_paint_balls_label(tmp_path):
    state = _state(tmp_path)
    out = SESSION_MANAGER.paint_balls(state, [[30.5, 30.5, 6.5]], 2, group=1, label=7)
    mv = state.current_mask_volume
    assert out == 7 and mv[6, 30, 30] == 7 and mv[6, 30, 33] == 0
    out = SESSION_MANAGER.paint_balls(state, [[30.5, 30.5, 6.5]], 1, group=1, label=0)
    assert out == 0 and state.current_mask_volume[6, 30, 30] == 0


def test_fill_into_a_new_label_gets_a_non_conflicting_group(tmp_path):
    state = _state(tmp_path)
    # fill cell 2 (which touches cell 1) with a label that does not exist yet
    SESSION_MANAGER.fill_cell(state, 6, 0, 10, 20, target_label=11)
    mv = state.current_mask_volume
    assert (mv[:, 5:15, 15:25] == 11).all() and not (mv == 2).any()
    SESSION_MANAGER.ensure_ncolor(state)
    assert state.label_group[11] != state.label_group[1]


def test_label_volume_kinds(tmp_path):
    state = _state(tmp_path)
    inst = SESSION_MANAGER.label_volume(state, "instance")
    grp = SESSION_MANAGER.label_volume(state, "group")
    assert np.array_equal(inst, state.current_mask_volume) and inst.dtype == np.uint8
    assert grp.dtype == np.uint8 and grp.flags.c_contiguous
    for lab in (1, 2, 3):
        assert (grp[state.current_mask_volume == lab] == state.label_group[lab]).all()
    state.current_mask_volume[0, 0, 0] = 300                 # cell labels widen past 8 bits
    assert SESSION_MANAGER.label_volume(state, "instance").dtype == np.uint16
