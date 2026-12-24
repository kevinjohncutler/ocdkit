"""Which file the masks of an image are saved to: beside it, never over a file that was already there."""

from __future__ import annotations

import errno
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import tifffile
from skimage import io as skio

pytest.importorskip("fastapi")

from ocdkit.viewer.exceptions import MaskFileChanged  # noqa: E402
from ocdkit.viewer.session import SessionManager  # noqa: E402


@pytest.fixture(autouse=True)
def _own_state(tmp_path, monkeypatch):
    monkeypatch.setenv("OCDKIT_VIEWER_STATE_DIR", str(tmp_path.with_name(tmp_path.name + "_state")))


def _labels(shape=(16, 20)):
    m = np.zeros(shape, np.uint32)
    m[..., 2:6, 2:6] = 1
    m[..., 8:12, 3:9] = 300
    return m


def _write(path, arr):
    if path.suffix == ".png":
        skio.imsave(path, arr, check_contrast=False)
    else:
        tifffile.imwrite(path, arr)


def _open(path, shape=(16, 20), mgr=None):
    if not path.exists():
        _write(path, (np.arange(np.prod(shape)) % 251).astype(np.uint8).reshape(shape))
    mgr = mgr or SessionManager()
    state = mgr.get_or_create(None)
    mgr.set_image(state, path)
    return mgr, state


def _save(mgr, state, labels) -> Path:
    """The file that the Save button writes for a 2D image."""
    answer = mgr.save_labels(state, state.current_path, labels)
    assert "path" in answer, answer.get("reason")
    return Path(answer["path"])


def _names(folder):
    return sorted(p.name for p in folder.iterdir())


@pytest.mark.parametrize("ext", [".tif", ".png", ".tiff", ".TIF"])
def test_first_save_makes_a_masks_file_and_later_saves_replace_it(tmp_path, ext):
    mgr, state = _open(tmp_path / f"a{ext}")
    labels = _labels()
    assert _save(mgr, state, labels) == tmp_path / "a_masks.tif"
    labels[2:6, 2:6] = 0
    assert _save(mgr, state, labels) == tmp_path / "a_masks.tif"
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), labels)
    assert np.array_equal(mgr.sidecar_mask_2d(state), labels)            # found again when the image is opened
    assert _names(tmp_path) == [f"a{ext}", "a_masks.tif"]


@pytest.mark.parametrize("image, existing", [
    ("a.tif", "a_masks.tif"), ("a.png", "a_masks.tif"), ("a.png", "a_masks.png"), ("a.png", "a_cp_masks.png")])
def test_a_mask_file_that_was_there_is_kept(tmp_path, image, existing):
    _write(tmp_path / existing, _labels().astype(np.uint16))
    before = (tmp_path / existing).read_bytes()
    edited = existing[:-4] + "_edited.tif"
    for factor in (2, 3):                        # also the second time, and in another session
        mgr, state = _open(tmp_path / image)
        new = _labels() * factor
        for _ in range(2):
            assert _save(mgr, state, new).name == edited
        assert (tmp_path / existing).read_bytes() == before
        assert np.array_equal(mgr.sidecar_mask_2d(state), new)           # the edited masks load from now on
    assert _names(tmp_path) == sorted([image, existing, edited])


def test_a_mask_file_of_another_shape_is_kept(tmp_path):
    tifffile.imwrite(tmp_path / "a_masks.tif", np.ones((4, 4), np.uint8))
    mgr, state = _open(tmp_path / "a.tif")
    assert _save(mgr, state, _labels()).name == "a_masks_edited.tif"
    assert tifffile.imread(tmp_path / "a_masks.tif").shape == (4, 4)
    assert np.array_equal(mgr.sidecar_mask_2d(state), _labels())


def test_only_the_session_that_made_the_file_replaces_it(tmp_path):
    mgr, first = _open(tmp_path / "a.tif")
    _, second = _open(tmp_path / "a.tif", mgr=mgr)
    assert _save(mgr, first, _labels()).name == "a_masks.tif"
    assert _save(mgr, second, _labels() * 2).name == "a_masks_edited.tif"
    assert _save(mgr, first, _labels() * 3).name == "a_masks.tif"
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), _labels() * 3)
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks_edited.tif"), _labels() * 2)


@pytest.mark.parametrize("change", ["other cells", "other shape", "damaged", "no permission"])
def test_a_masks_file_that_was_changed_since_is_kept(tmp_path, change):
    """It is not what the session has written any more, or nobody can tell."""
    mgr, state = _open(tmp_path / "a.tif")
    path = _save(mgr, state, _labels())
    os.utime(path, (1e9, 1e9))                   # only its time: the cells are the same
    assert _save(mgr, state, _labels() * 2) == path
    if change == "damaged":
        path.write_bytes(path.read_bytes()[:-150])
    elif change == "no permission":
        path.chmod(0)
        if os.access(path, os.R_OK):             # Windows, or running as root
            pytest.skip("a file cannot be made unreadable here")
    else:
        tifffile.imwrite(path, np.full((16, 20) if change == "other cells" else (5, 16, 20), 9, np.uint8),
                         photometric="minisblack")
    before = os.stat(path)
    for factor in (3, 4):                        # and it goes on in the file that is loaded from now on
        assert _save(mgr, state, _labels() * factor).name == "a_masks_edited.tif"
        assert np.array_equal(mgr.sidecar_mask_2d(state), _labels() * factor)
    after = os.stat(path)
    assert (before.st_mtime_ns, before.st_size, before.st_ino) == (after.st_mtime_ns, after.st_size, after.st_ino)


def test_saves_at_the_same_time(tmp_path):
    """Of one session, they make one file. Of several, nobody replaces the masks of the first one."""
    mgr = SessionManager()
    for n in range(10):
        image = tmp_path / f"{n}.tif"
        states = [_open(image, mgr=mgr)[1] for _ in range(2)]
        with ThreadPoolExecutor(4) as pool:
            jobs = [(k, pool.submit(_save, mgr, states[k], _labels() * (k + 1))) for k in (0, 0, 1, 1)]
        saved = [{job.result().name for k, job in jobs if k == s} for s in (0, 1)]
        assert sorted(map(sorted, saved)) == [[f"{n}_masks.tif"], [f"{n}_masks_edited.tif"]]
        for k, (name,) in enumerate(saved):
            assert np.array_equal(tifffile.imread(tmp_path / name), _labels() * (k + 1))


def test_save_waits_while_another_program_has_the_file_open(tmp_path, monkeypatch):
    """Windows refuses to replace such a file, usually for a moment only."""
    replace, refused = os.replace, []

    def refuse_twice(new, path):
        if len(refused) < 2:
            refused.append(path)
            raise PermissionError(errno.EACCES, "Access is denied")
        replace(new, path)

    monkeypatch.setattr(os, "replace", refuse_twice)
    mgr, state = _open(tmp_path / "a.tif")
    assert _save(mgr, state, _labels()) == tmp_path / "a_masks.tif"
    assert len(refused) == 2
    assert np.array_equal(tifffile.imread(tmp_path / "a_masks.tif"), _labels())


def test_volume_masks_that_came_from_no_file(tmp_path):
    """The autosave and the Save button write one file."""
    shape = (6, 16, 20)
    mgr, state = _open(tmp_path / "v.tif", shape)
    assert state.current_volume is not None
    assert mgr.save_mask(state) is None                                  # there are no masks to save
    state.current_mask_volume = _labels(shape)
    mgr.schedule_autosave(state)
    assert mgr.flush_autosave(state)
    for _ in range(2):
        assert mgr.save_mask(state)["path"] == str(tmp_path / "v_masks_edited.tif")
    assert np.array_equal(tifffile.imread(tmp_path / "v_masks_edited.tif"), _labels(shape))
    assert _names(tmp_path) == ["v.tif", "v_masks_edited.tif"]


@pytest.mark.parametrize("other", ["a.png", "a.jpg", "a.tiff", "a.PNG"])
def test_two_images_with_one_name_have_masks_of_their_own(tmp_path, other):
    images = [tmp_path / "a.tif", tmp_path / other]
    for path in images:
        _write(path, np.zeros((16, 20), np.uint8)) if path.suffix != ".jpg" else skio.imsave(
            path, np.zeros((16, 20, 3), np.uint8), check_contrast=False)     # in color: still one size
    for factor in (1, 2):                        # also in a later session
        for k, path in enumerate(images, 1):
            mgr, state = _open(path)
            for _ in range(2):
                _save(mgr, state, _labels() * k * factor)
        for k, path in enumerate(images, 1):
            assert np.array_equal(mgr.sidecar_mask_2d(_open(path)[1]), _labels() * k * factor)
    assert not list(tmp_path.glob("a_masks*"))


def test_the_masks_from_before_there_were_two_images_are_kept(tmp_path):
    """Both show them, neither writes them, and each goes on with its own, also when it is alone again."""
    mgr, first = _open(tmp_path / "a.tif")
    old = _save(mgr, first, _labels())
    before = old.read_bytes()
    _, second = _open(tmp_path / "a.png", mgr=mgr)
    assert np.array_equal(mgr.sidecar_mask_2d(second), _labels())
    new = _save(mgr, second, _labels() * 2)
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels())
    assert len({old, new, _save(mgr, first, _labels() * 3)}) == 3
    assert old.read_bytes() == before
    (tmp_path / "a.png").unlink()
    mgr, first = _open(tmp_path / "a.tif")
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels() * 3)
    _save(mgr, first, _labels() * 4)
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels() * 4)
    assert np.array_equal(tifffile.imread(new), _labels() * 2)


def test_two_volumes_with_one_name_have_masks_of_their_own(tmp_path):
    shape = (6, 16, 20)
    images = [tmp_path / "v.tif", tmp_path / "v.tiff"]
    for path in images:
        _write(path, np.zeros(shape, np.uint8))
    tifffile.imwrite(tmp_path / "v_masks.tif", _labels(shape))
    for k, path in enumerate(images, 2):
        mgr, state = _open(path, shape)
        assert state.current_mask_volume.max() == 300                    # the masks that were there
        state.current_mask_volume = _labels(shape) * k
        mgr.schedule_autosave(state)
        assert mgr.flush_autosave(state)
        assert "path" in mgr.save_mask(state)
    for k, path in enumerate(images, 2):
        assert np.array_equal(_open(path, shape)[1].current_mask_volume, _labels(shape) * k)
    assert np.array_equal(tifffile.imread(tmp_path / "v_masks.tif"), _labels(shape))


def _version(mgr, state):
    return mgr.build_config(state)["maskVersion"]


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("one_browser", [False, True])
def test_a_window_does_not_replace_cells_it_has_not_seen(tmp_path, existing, one_browser):
    if existing:
        tifffile.imwrite(tmp_path / "a_masks.tif", _labels())
    mgr, first = _open(tmp_path / "a.tif")
    second = first if one_browser else _open(tmp_path / "a.tif", mgr=mgr)[1]
    one, two = _version(mgr, first), _version(mgr, second)
    assert one == two and bool(one) == existing
    image = first.current_path
    for k in (2, 3):                             # a window goes on from its own saves
        one = mgr.save_labels(first, image, _labels() * k, base=one)["version"]
    with pytest.raises(MaskFileChanged) as refused:
        mgr.save_labels(second, image, _labels() * 4, base=two)
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels() * 3)
    assert mgr.save_labels(second, image, _labels() * 3, base=two)["version"]      # the same cells: nothing to lose

    two = mgr.mask_version(image, (16, 20), read=True)
    two = mgr.save_labels(second, image, _labels() * 4, base=two)["version"]        # "Save anyway"
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels() * 4)
    with pytest.raises(MaskFileChanged) as refused:
        mgr.save_labels(first, image, _labels() * 5, base=one)
    one = refused.value.detail["version"]
    mgr.save_labels(first, image, _labels() * 5, base=one)
    assert np.array_equal(mgr.sidecar_mask_2d(first), _labels() * 5)


def test_a_new_time_of_the_file_alone_is_no_change(tmp_path):
    mgr, state = _open(tmp_path / "a.tif")
    answer = mgr.save_labels(state, state.current_path, _labels(), base="")
    os.utime(answer["path"], (1e9, 1e9))
    assert mgr.save_labels(state, state.current_path, _labels() * 2, base=answer["version"])["path"] == answer["path"]
    os.unlink(answer["path"])                    # nor is there anything to lose without a file
    assert mgr.save_labels(state, state.current_path, _labels() * 3, base=answer["version"])["path"] == answer["path"]


def test_windows_that_save_at_the_same_time(tmp_path):
    """One of them wins, and each of the others hears of it."""
    mgr = SessionManager()
    states = [_open(tmp_path / "a.tif", mgr=mgr)[1] for _ in range(4)]

    def save(k):
        try:
            return mgr.save_labels(states[k], states[k].current_path, _labels() * (k + 1), base="")["path"]
        except MaskFileChanged:
            return None

    with ThreadPoolExecutor(4) as pool:
        saved = list(pool.map(save, range(4)))
    (winner,) = [k for k, path in enumerate(saved) if path]
    assert np.array_equal(mgr.sidecar_mask_2d(states[0]), _labels() * (winner + 1))
    assert _names(tmp_path) == ["a.tif", "a_masks.tif"]
