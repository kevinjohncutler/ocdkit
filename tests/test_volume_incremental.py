"""An edit of a volume mask updates what is known about the labels in place.

The color group of every voxel, the label → group map, and the size and place of
every label are worked out from the whole mask once. After that each edit, undo, and
redo changes them only where it changes the labels, so its cost does not depend on the
size of the volume. These tests compare the result with a full rebuild after every step.
"""
import threading
import time

import numpy as np
import pytest

pytest.importorskip("imageio")
pytest.importorskip("ncolor")
ndimage = pytest.importorskip("scipy.ndimage")
tifffile = pytest.importorskip("tifffile")

from ocdkit.viewer.session import SESSION_MANAGER as M
from ocdkit.viewer.session import SessionManager, SessionState

SHAPE = (10, 36, 40)


def _state(mask, groups=None):
    """A session with *mask* on a volume that has no file, so nothing is saved."""
    state = SessionState(session_id="test", current_path=None, directory=None)
    state.current_volume = np.zeros(SHAPE if mask is None else mask.shape, np.uint8)
    state.current_mask_volume, state.label_group = mask, groups
    return state


def _cells(seed, shape=SHAPE, n=12, dtype=np.uint8):
    """Random ellipsoids that touch and cut into each other."""
    rng, grid = np.random.default_rng(seed), np.indices(shape)
    mask = np.zeros(shape, dtype)
    for label in range(1, n + 1):
        center, radii = rng.uniform(0, shape), rng.uniform(2, 7, 3)
        mask[sum(((g - c) / r) ** 2 for g, c, r in zip(grid, center, radii)) <= 1] = label
    return mask


def _check(state):
    """What the session knows about its labels equals what a full rebuild finds."""
    mask, groups = state.current_mask_volume, state.label_group
    labels, counts = np.unique(mask[mask > 0], return_counts=True)
    assert set(groups) == set(labels.tolist()) and all(g > 0 for g in groups.values())
    lut = np.zeros(int(mask.max()) + 1, np.int64)
    lut[list(groups)] = list(groups.values())
    assert np.array_equal(state.current_ncolor_volume, lut[mask])
    assert M.ncolor_map(state) == lut.tolist()
    rebuilt = _state(mask, dict(groups))
    assert np.array_equal(M.ensure_ncolor(rebuilt), state.current_ncolor_volume)
    assert state.label_count == rebuilt.label_count == dict(zip(labels.tolist(), counts.tolist()))
    for label, n in state.label_count.items():         # its box holds all of a label
        assert np.count_nonzero(mask[state.label_box[label]] == label) == n


@pytest.mark.parametrize("seed", range(4))
def test_a_label_in_pieces_has_one_color_unlike_all_it_touches(seed):
    blocks = np.random.default_rng(seed).integers(1, 12, (3, 6, 6))
    mask = np.kron(blocks, np.ones((3, 5, 5), np.uint8)).astype(np.uint8)
    state = _state(mask)
    group = M.ensure_ncolor(state)
    _check(state)
    for axis in range(3):
        a, b = (np.moveaxis(x, axis, 0) for x in (mask, group))
        assert not np.any((a[1:] != a[:-1]) & (b[1:] == b[:-1]))


def _random_edit(state, rng):
    """One random stroke, fill, or slice; returns the label it answered, if any."""
    shape = state.current_volume.shape
    here = [] if state.current_mask_volume is None else np.unique(state.current_mask_volume).tolist()
    label = int(rng.choice([*here, 300 + int(rng.integers(50))]))      # one there is, 0, or a new one
    group = int(rng.integers(0, 6))
    axis = int(rng.integers(3))
    z = int(rng.integers(shape[axis]))
    h, w = (n for a, n in enumerate(shape) if a != axis)
    voxel = [int(rng.integers(n)) for n in shape]
    op = rng.choice(["disk", "balls", "component", "cell", "slice", "clear"], p=[.42, .2, .15, .15, .05, .03])
    if op == "disk":
        yy, xx = np.mgrid[:h, :w]
        disk = (yy - rng.uniform(0, h)) ** 2 + (xx - rng.uniform(0, w)) ** 2 < rng.uniform(1, 7) ** 2
        return M.paint_sphere(state, z, axis, group, int(rng.integers(0, 6)), disk,
                              label=label if rng.random() < 0.4 else None)
    if op == "balls":
        return M.paint_balls(state, rng.uniform(-2, [n + 2 for n in shape[::-1]], (int(rng.integers(1, 4)), 3)),
                             float(rng.uniform(0.5, 5)), group, label=label if rng.random() < 0.4 else None)
    if op == "clear":
        return M.clear_mask(state) and None
    if op == "slice":
        labels = ndimage.zoom(rng.integers(0, 4, (h // 6 + 1, w // 6 + 1)), 6, order=0)[:h, :w] * 100
        return M.set_mask_slice(state, z, labels.astype(np.uint16).tobytes(), "uint16", axis)
    how = [dict(erase=True), dict(target_label=label), dict(target_label=label, group=group), dict(group=group)]
    how = how[int(rng.integers(4))]
    if op == "component":
        return M.fill_cell(state, voxel[0], 0, voxel[1], voxel[2], **how)
    return M.fill_label(state, label, **how)


@pytest.mark.parametrize("seed", range(10))
def test_random_edits_undo_and_redo_match_a_full_rebuild(seed):
    rng = np.random.default_rng(seed)
    state = _state(_cells(seed, dtype=[np.uint8, np.uint16, np.uint32][seed % 3]) if seed % 5 else None)

    def snapshot():
        if state.current_mask_volume is None:
            return np.zeros(SHAPE), {}, np.zeros(SHAPE)
        return state.current_mask_volume.copy(), dict(state.label_group), state.current_ncolor_volume.copy()

    M.ncolor_map(state)
    timeline, at, did = [snapshot()], 0, {"edit": 0, "undo": 0, "redo": 0}
    for _ in range(140):
        op = rng.choice(["edit", "undo", "redo"], p=[0.35, 0.35, 0.3])
        if op == "edit":
            answer = _random_edit(state, rng)
            (mask, groups, _), (new_mask, new_groups, _) = timeline[at], snapshot()
            if np.array_equal(mask, new_mask) and groups == new_groups:
                assert len(state.undo_stack or []) == at    # nothing changed, so there is nothing to undo
            else:
                timeline, at = [*timeline[:at + 1], snapshot()], at + 1
                did[op] += 1
            for label in groups.keys() & new_groups.keys() - {answer}:
                assert new_groups[label] == groups[label], "a cell that was not edited changed color"
        elif getattr(M, op)(state):
            at += 1 if op == "redo" else -1
            did[op] += 1
        assert (M.can_undo(state), M.can_redo(state)) == (at > 0, at < len(timeline) - 1)
        for now, then in zip(snapshot(), timeline[at]):
            assert np.array_equal(now, then) if isinstance(now, np.ndarray) else now == then
        if state.current_mask_volume is not None:
            _check(state)
    assert min(did.values()) > 9                            # the walk did take all three kinds of step


def test_a_new_cell_gets_a_color_that_its_neighbors_do_not_have():
    state = _state(_cells(3, n=20))
    M.ensure_ncolor(state)
    rng = np.random.default_rng(3)
    for new in range(100, 130):
        z, y, x = (int(rng.integers(n)) for n in SHAPE)
        yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]]
        M.paint_sphere(state, z, 0, 0, 3, (yy - y) ** 2 + (xx - x) ** 2 < 25, label=new)
        cell = state.current_mask_volume == new
        around = np.unique(state.current_mask_volume[ndimage.binary_dilation(cell) & ~cell])
        assert state.label_group[new] not in {state.label_group[n] for n in around.tolist() if n}


def test_the_first_cells_of_a_mask_are_colored_together():
    """Written into an empty mask, they get the few colors of the full computation."""
    rng = np.random.default_rng(4)
    labels = ndimage.zoom(rng.permutation(np.arange(1, 1 + 9 * 10)).reshape(9, 10), 4, order=0).astype(np.uint16)
    state = _state(None)
    M.set_mask_slice(state, 5, labels.tobytes(), "uint16")
    _check(state)
    assert M.ncolor_map(state) == M.ncolor_map(_state(state.current_mask_volume.copy()))
    assert max(state.label_group.values()) <= 4


def test_recoloring_a_cell_is_an_undo_step():
    mask = np.zeros(SHAPE, np.uint8)
    mask[2:8, 5:15, 5:15], mask[2:8, 20:30, 20:30] = 1, 2          # two cells that do not touch
    state = _state(mask)
    was = M.ncolor_map(state)[2]
    M.paint_sphere(state, 0, 0, 0, 0, np.ones(SHAPE[1:], bool), label=3)
    assert M.fill_cell(state, 4, 0, 25, 25, group=5) == 2
    assert M.ncolor_map(state)[2] == 5
    _check(state)
    assert M.undo(state) and M.ncolor_map(state)[2] == was         # and not the stroke before it
    assert 3 in state.label_group
    _check(state)
    assert M.redo(state) and M.ncolor_map(state)[2] == 5
    _check(state)
    depth = len(state.undo_stack)
    M.fill_label(state, 2, group=5)                                # the color it has already
    assert len(state.undo_stack) == depth


def test_an_edit_does_not_scan_the_volume(monkeypatch):
    """No search through the labels sees more than the surroundings of the edit."""
    import fastremap
    import ncolor

    shape = (32, 128, 128)
    z, y, x = np.indices(shape)
    mask = (z // 16 * 64 + y // 16 * 8 + x // 16 + 1).astype(np.uint16)
    mask[(z % 16 == 0) | (y % 16 == 0) | (x % 16 == 0)] = 0        # 128 cells
    state = _state(mask)
    M.ensure_ncolor(state)
    seen = {}

    def watch(module, name):
        real = getattr(module, name)

        def watched(array, *args, **kwargs):
            seen[name] = max(seen.get(name, 0), np.size(array))
            return real(array, *args, **kwargs)
        monkeypatch.setattr(module, name, watched)

    for name in ("unique", "take", "bincount", "isin"):
        watch(np, name)
    for name in ("unique", "renumber", "component_map"):
        watch(fastremap, name)
    for name in ("find_objects", "label", "binary_dilation", "distance_transform_edt", "maximum_filter"):
        watch(ndimage, name)
    watch(ncolor, "label")
    yy, xx = np.mgrid[:128, :128]
    dab = (yy - 60) ** 2 + (xx - 60) ** 2 < 25
    for edit in (lambda: M.paint_sphere(state, 8, 0, 2, 0, dab),
                 lambda: M.paint_sphere(state, 8, 0, 2, 5, dab),
                 lambda: M.paint_sphere(state, 8, 0, 0, 0, dab, label=999),
                 lambda: M.paint_sphere(state, 8, 0, 0, 0, dab),
                 lambda: M.paint_balls(state, [[40.5, 40.5, 20.5], [60.5, 40.5, 20.5]], 4, 3),
                 lambda: M.fill_cell(state, 8, 0, 8, 8, group=7),
                 lambda: M.fill_cell(state, 8, 0, 8, 8, erase=True),
                 lambda: M.fill_label(state, 77, target_label=3),
                 lambda: M.undo(state), lambda: M.undo(state), lambda: M.redo(state)):
        edit()
        assert M.ncolor_map(state)
    assert seen and max(seen.values()) < mask.size / 20, seen
    monkeypatch.undo()
    _check(state)


def test_writing_a_slice_is_one_undo_step_and_is_saved(tmp_path):
    img, mask = tmp_path / "vol.tif", _cells(1)
    tifffile.imwrite(str(img), np.random.default_rng(0).integers(0, 255, SHAPE, np.uint8))
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), mask)
    state = M.get_or_create(None)
    M.set_image(state, img)
    labels = np.zeros((SHAPE[0], SHAPE[2]), np.uint32)
    labels[2:6, 4:9], labels[2:6, 9:14] = 70, 300                  # 300 does not fit the 8 bits of the file
    M.set_mask_slice(state, 7, labels.tobytes(), "uint32", axis=1)
    expected = mask.astype(np.uint32)
    expected[:, 7] = labels
    assert np.array_equal(state.current_mask_volume, expected)
    _check(state)
    assert state.label_group[70] != state.label_group[300]
    assert M.flush_autosave(state)
    assert np.array_equal(tifffile.imread(tmp_path / "vol_masks_edited.tif"), expected)
    M.set_mask_slice(state, 7, labels.tobytes(), "uint32", axis=1)     # the same again changes nothing
    assert len(state.undo_stack) == 1 and not state.mask_unsaved
    assert M.undo(state) and not M.can_undo(state)
    assert np.array_equal(state.current_mask_volume, mask)
    _check(state)


def test_undo_history_is_limited_by_its_size(monkeypatch):
    monkeypatch.setattr(M, "UNDO_BYTES", 20_000)
    state, rng = _state(_cells(2)), np.random.default_rng(2)
    for z in range(8):
        before = state.current_mask_volume.copy()
        M.set_mask_slice(state, z, rng.integers(0, 200, SHAPE[1:]).astype(np.uint8).tobytes(), "uint8")
        assert sum(edit.nbytes for edit in state.undo_stack) <= 20_000
    assert 1 < len(state.undo_stack) < 8
    assert M.undo(state) and np.array_equal(state.current_mask_volume, before)
    monkeypatch.setattr(M, "UNDO_BYTES", 10)
    M.redo(state)
    M.paint_sphere(state, 9, 0, 0, 0, rng.random(SHAPE[1:]) < 0.5, label=5)
    assert len(state.undo_stack) == 1                              # the last edit can always be undone


def test_clearing_says_whether_undo_keeps_it_and_undo_gives_all_of_it_back(monkeypatch):
    state = _state(_cells(0))
    M.ensure_ncolor(state)
    labels, boxes = state.current_mask_volume.copy(), dict(state.label_box)
    assert M.clear_mask(state) and not state.current_mask_volume.any()
    assert M.clear_check(state) == {"cells": 0, "kept": True} and not M.clear_mask(state)
    [step] = state.undo_stack
    assert M.undo(state) and np.array_equal(state.current_mask_volume, labels)
    _check(state)
    assert state.label_box == boxes                        # (a later edit of a cell stays as small as it was)
    for limit in (step.nbytes, step.nbytes - 1):
        monkeypatch.setattr(M, "UNDO_BYTES", limit)
        assert M.clear_check(state) == {"cells": len(boxes), "kept": step.nbytes <= limit}


def test_edits_from_several_threads_do_not_mix(monkeypatch):
    """Two strokes over each other, while a third thread undoes, redoes, and reads as the
    page does. Each step is applied and recorded as a whole, so undoing all of them
    restores the mask, and redoing them gives the last one again."""
    import fastremap

    real = fastremap.unique

    def slow(*args, **kwargs):
        time.sleep(0.0005)                                         # another thread runs in the middle of an edit
        return real(*args, **kwargs)

    mask = _cells(5)
    state, errors, drawn = _state(mask.copy()), [], threading.Event()
    M.ensure_ncolor(state)
    groups = dict(state.label_group)
    monkeypatch.setattr(fastremap, "unique", slow)
    start = threading.Barrier(3)
    yy, xx = np.mgrid[:SHAPE[1], :SHAPE[2]]

    def draw(label):
        rng = np.random.default_rng(label)
        for _ in range(45):                                        # (the history holds 100 steps)
            y, x = rng.uniform(5, 30, 2)
            M.paint_sphere(state, int(rng.integers(3)), 0, 0, 2, (yy - y) ** 2 + (xx - x) ** 2 < 30, label=label)

    def undo_and_read():
        while not drawn.is_set():
            M.undo(state), M.ncolor_map(state), M.redo(state), M.mask_slice(state, 1), M.label_volume(state)

    def run(work, *args):
        start.wait(10)
        try:
            work(*args)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=args) for args in ((draw, 200), (draw, 300), (undo_and_read,))]
    for t in threads:
        t.start()
    for t in threads[:2]:
        t.join(60)
    drawn.set()
    threads[2].join(60)
    assert not errors
    _check(state)
    last, steps = state.current_mask_volume.copy(), len(state.undo_stack)
    while M.undo(state):
        pass
    assert np.array_equal(state.current_mask_volume, mask) and state.label_group == groups
    _check(state)
    assert steps and all(M.redo(state) for _ in range(steps))
    assert np.array_equal(state.current_mask_volume, last)


def test_a_dragged_ball_stroke_is_the_union_of_its_balls():
    rng, shape = np.random.default_rng(0), (12, 30, 34)
    zz, yy, xx = np.indices(shape) + 0.5
    for _ in range(20):
        a, b = rng.uniform(-4, [38, 34, 16], (2, 3))
        radius = float(rng.uniform(0.5, 6))
        mask, origin = SessionManager.ball_stroke_mask(shape, [a, b], radius)
        painted = np.zeros(shape, bool)
        if mask is not None:
            painted[tuple(slice(o, o + n) for o, n in zip(origin, mask.shape))] = mask
        steps = max(1, int(np.ceil(np.linalg.norm(b - a) / (0.5 * radius))))
        balls = [(xx - x) ** 2 + (yy - y) ** 2 + (zz - z) ** 2 <= radius ** 2
                 for x, y, z in (a + (b - a) * i / steps for i in range(steps + 1))]
        assert np.count_nonzero(painted ^ np.any(balls, axis=0)) <= 1       # rounding on the surface
