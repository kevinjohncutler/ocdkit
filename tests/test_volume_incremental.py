"""Label edits of a volume update the group volume and the counts at the edited
voxels only. After any sequence of edits they must equal a full recomputation."""
import io

import numpy as np
import pytest

from ocdkit.viewer.session import SESSION_MANAGER, _count_labels, _encode_png, _read_array, _volume_levels


def _state(tmp_path, seed):
    import tifffile

    rng = np.random.default_rng(seed)
    shape = (8, 32, 36)
    path = tmp_path / "vol.tif"
    tifffile.imwrite(path, rng.integers(0, 4000, shape, dtype=np.uint16))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    if seed % 2:
        mv = np.zeros(shape, np.uint8)
        for lab in range(1, 9):
            z, y, x = (int(rng.integers(0, n - 4)) for n in shape)
            mv[z:z + 3, y:y + 8, x:x + 8] = lab
        state.current_mask_volume = mv
        state.current_ncolor_volume = None
        state.label_group = None
    return state, rng


def _check(state):
    mv = state.current_mask_volume
    if mv is None:
        return
    groups = SESSION_MANAGER.ensure_ncolor(state)
    counts = _count_labels(mv)
    n = max(len(counts), len(state.label_counts))
    counts = np.pad(counts, (0, n - len(counts)))
    assert np.array_equal(counts, np.pad(state.label_counts, (0, n - len(state.label_counts))))
    lut = np.zeros(n, int)
    for lab, group in state.label_group.items():
        if lab < n:
            lut[lab] = group
    assert (lut[np.flatnonzero(counts[1:]) + 1] > 0).all()        # every cell has a color
    assert np.array_equal(groups, lut[mv])


@pytest.mark.parametrize("seed", range(6))
def test_edits_match_a_full_recomputation(tmp_path, seed):
    state, rng = _state(tmp_path, seed)
    m = SESSION_MANAGER
    shape = state.current_volume.shape
    for _ in range(40):
        op, axis = int(rng.integers(0, 6)), int(rng.integers(0, 3))
        z, group = int(rng.integers(0, shape[axis])), int(rng.integers(0, 5))
        plane = [n for i, n in enumerate(shape) if i != axis]
        y, x = (int(rng.integers(0, n - 2)) for n in plane)
        if op == 0:
            fp = np.zeros(plane, bool)
            fp[y:y + 5, x:x + int(rng.integers(2, 20))] = True
            label = None if rng.random() < 0.6 else int(rng.integers(0, 300))
            m.paint_sphere(state, z, axis, group, int(rng.integers(0, 4)), fp, label=label)
        elif op == 1:
            m.paint_balls(state, [[float(rng.uniform(0, n)) for n in shape[::-1]] for _ in range(2)], 3.0, group)
        elif op == 2:
            m.fill_cell(state, z, axis, y, x, group=group, erase=bool(rng.random() < 0.3))
        elif op == 3:
            m.fill_label(state, int(rng.integers(1, 9)), group=group, erase=bool(rng.random() < 0.3))
        elif op == 4:
            m.undo(state)
        else:
            m.redo(state)
        _check(state)


def test_undo_restores_the_labels_and_colors(tmp_path):
    state, _ = _state(tmp_path, 1)
    SESSION_MANAGER.ensure_ncolor(state)
    labels, colors = state.current_mask_volume.copy(), dict(state.label_group)
    fp = np.zeros((32, 36), bool)
    fp[2:30, 10:14] = True
    SESSION_MANAGER.paint_sphere(state, 3, 0, 2, 2, fp)
    assert not np.array_equal(state.current_mask_volume, labels)
    assert SESSION_MANAGER.undo(state)
    assert np.array_equal(state.current_mask_volume, labels) and state.label_group == colors
    _check(state)


def test_empty_mask_slices_are_flagged(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_mask_slice

    state, _ = _state(tmp_path, 0)
    fp = np.zeros((32, 36), bool)
    fp[4:9, 4:9] = True
    SESSION_MANAGER.paint_sphere(state, 3, 0, 1, 0, fp)
    full = api_mask_slice(state.session_id, z=3, skip_empty=True)
    assert full.headers["X-Mask-Empty"] == "0" and len(full.body) == 32 * 36
    assert api_mask_slice(state.session_id, z=5, skip_empty=True).body == b""
    empty = api_mask_slice(state.session_id, z=5)
    assert empty.headers["X-Mask-Empty"] == "1" and empty.body == bytes(32 * 36)


@pytest.mark.parametrize("options", [{}, {"compression": "zlib"}, {"imagej": True}, {"bigtiff": True},
                                     {"byteorder": ">"}, {"tile": (32, 32)}])
def test_tiff_volumes_read_exactly(tmp_path, options):
    import tifffile

    vol = np.random.default_rng(0).integers(0, 60000, (5, 40, 48), dtype=np.uint16)
    path = tmp_path / "v.tif"
    tifffile.imwrite(path, vol, **options)
    got = _read_array(path)
    assert got.shape == vol.shape and np.array_equal(got, vol)


@pytest.mark.parametrize("level", [0, 1])
@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 3), (20, 30, 4)])
def test_png_is_lossless(level, shape):
    from imageio import v2 as imageio

    a = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    assert np.array_equal(np.asarray(imageio.imread(io.BytesIO(_encode_png(a, level)))), a)


@pytest.mark.parametrize("dtype,lo,hi", [("u2", 0, 65536), ("u2", 180, 4001), ("u1", 3, 200), ("i2", -3000, 2500),
                                         ("i1", -100, 90), ("u2", 7, 8), (">u2", 5, 900), ("f4", 0, 100)])
def test_volume_levels_match_the_direct_conversion(dtype, lo, hi):
    from ocdkit.viewer.sample_image import _normalize_uint8
    from ocdkit.viewer.session import _to_u16

    vol = np.random.default_rng(2).integers(lo, hi, (6, 50, 60)).astype(dtype)
    u8, (u16, value_range) = _volume_levels(vol)
    want16, want_range = _to_u16(vol)
    assert u8.dtype == np.uint8 and np.array_equal(u8, _normalize_uint8(vol))
    assert u16.dtype == np.uint16 and np.array_equal(u16, want16) and value_range == want_range


def test_volume_histogram_counts_every_voxel(tmp_path):
    state, _ = _state(tmp_path, 0)
    hist = SESSION_MANAGER.volume_histogram(state)
    assert np.array_equal(hist, np.bincount(state.source_u16.ravel(), minlength=65536)) and hist.dtype == np.uint32
