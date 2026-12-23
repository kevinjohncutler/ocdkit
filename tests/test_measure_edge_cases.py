"""Masks that differ in shape, crops of volumes, and empty input."""
import tracemalloc

import numpy as np
import pytest

from ocdkit.measure import (
    average_precision, crop_bbox, diameters, extract_patches, intersection_over_union,
    label_overlap, make_square, true_positive,
)


# ---------------------------------------------------------------------------
# overlap and scores
# ---------------------------------------------------------------------------

class TestLabelOverlap:
    @pytest.mark.parametrize("other", [(10, 10), (30, 20), (600,)])
    def test_different_shapes_raise(self, other):
        # Small arrays: reading past the end of large ones ends the process.
        with pytest.raises(ValueError, match="shape"):
            label_overlap(np.ones((20, 30), np.int32), np.ones(other, np.int32))

    def test_negative_labels_raise(self):
        good = np.ones((4, 4), np.int32)
        for pair in ((good, -good), (-good, good)):
            with pytest.raises(ValueError, match="negative"):
                label_overlap(*pair)

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32, np.int64])
    def test_counts(self, dtype):
        rng = np.random.default_rng(0)
        x, y = rng.integers(0, 256, (2, 40, 50)).astype(dtype)
        x[0, 0] = y[0, 0] = 255
        expected = np.zeros((256, 256), int)
        np.add.at(expected, (x.ravel().astype(int), y.ravel().astype(int)), 1)
        assert np.array_equal(label_overlap(x, y), expected)


def _cells(*labels, size=8):
    """One row of square cells with the given labels, split by background."""
    out = np.zeros((size + 2, len(labels) * (size + 2)), np.int32)
    for i, label in enumerate(labels):
        out[1:1 + size, i * (size + 2) + 1:(i + 1) * (size + 2) - 1] = label
    return out


class TestAveragePrecision:
    def test_perfect_match(self):
        masks = _cells(1, 2, 3)
        ap, tp, fp, fn = average_precision(masks, masks, (0.5, 0.9))
        assert ap.tolist() == [1, 1]
        assert (tp.tolist(), fp.tolist(), fn.tolist()) == ([3, 3], [0, 0], [0, 0])

    def test_no_overlap(self):
        result = average_precision(_cells(1, 0, 0), _cells(0, 1, 2), 0.5)
        assert (result.ap, result.tp, result.fp, result.fn) == (0, 0, 2, 1)

    def test_background_is_not_a_match(self):
        iou = intersection_over_union(_cells(1, 0), _cells(0, 1))
        assert true_positive(iou[1:, 1:], 0.5) == 0

    def test_split_cell(self):
        true = _cells(1, 2)
        pred = true.copy()
        pred[:, 7:10][pred[:, 7:10] == 1] = 3       # a quarter of cell 1
        result = average_precision(true, pred, (0.5, 0.9))
        assert (result.tp.tolist(), result.fp.tolist(), result.fn.tolist()) == ([2, 1], [1, 2], [0, 1])
        assert np.allclose(result.ap, [2 / 3, 1 / 4])

    @pytest.mark.filterwarnings("error")
    def test_empty_masks(self):
        some, none = _cells(1, 2), _cells(0, 0)
        missed = average_precision(some, none, 0.5)
        extra = average_precision(none, some, 0.5)
        assert (missed.ap, missed.tp, missed.fp, missed.fn) == (0, 0, 0, 2)
        assert (extra.ap, extra.tp, extra.fp, extra.fn) == (0, 0, 2, 0)
        assert np.isnan(average_precision(none, none, 0.5).ap).all()

    def test_labels_with_gaps_need_no_large_matrix(self):
        true, pred = _cells(1, 500, 100_000), _cells(70_000, 3, 9)
        average_precision(true, pred)
        tracemalloc.start()
        try:
            result = average_precision(true, pred)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert result.ap.tolist() == [1, 1, 1]
        assert peak < 5e6

    def test_bad_input_raises(self):
        with pytest.raises(ValueError, match="shape"):
            average_precision(_cells(1), _cells(1, 2))
        with pytest.raises(ValueError, match="negative"):
            average_precision(_cells(1), -_cells(1))


# ---------------------------------------------------------------------------
# crops
# ---------------------------------------------------------------------------

BOXES = {
    2: ((60, 80), (slice(20, 40), slice(25, 55))),
    3: ((40, 60, 80), (slice(15, 21), slice(20, 40), slice(25, 55))),
}


def _slices(starts, stops):
    return tuple(slice(int(a), int(b)) for a, b in zip(starts, stops))


@pytest.mark.parametrize("ndim", [2, 3])
class TestCropBbox:
    def _mask(self, ndim):
        shape, box = BOXES[ndim]
        mask = np.zeros(shape, np.int32)
        mask[box] = 1
        return mask, box

    @pytest.mark.parametrize("options", [{}, {"binary": True}, {"get_biggest": True}])
    def test_object_plus_padding(self, ndim, options):
        mask, box = self._mask(ndim)
        got = crop_bbox(mask, pad=5, iterations=0, **options)
        got = got if options.get("binary") else got[0]
        assert got == tuple(slice(s.start - 5, s.stop + 5) for s in box)

    @pytest.mark.parametrize("binary", [False, True])
    def test_square(self, ndim, binary):
        mask, box = self._mask(ndim)
        got = crop_bbox(mask, pad=2, iterations=0, square=True, binary=binary)
        got = got if binary else got[0]
        assert mask[got].shape == (34,) * ndim
        for g, s in zip(got, box):
            assert g.start <= s.start - 2 and g.stop >= s.stop + 2

    def test_padding_shrinks_evenly_at_the_border(self, ndim):
        mask = np.zeros((40,) * ndim, np.int32)
        mask[(slice(3, 9),) + (slice(15, 25),) * (ndim - 1)] = 1
        got, = crop_bbox(mask, pad=10, iterations=0)
        assert got == (slice(0, 12),) + (slice(12, 28),) * (ndim - 1)

    def test_binary_merges_the_boxes_and_pads_once(self, ndim):
        mask = np.zeros((60,) * ndim, np.int32)
        mask[(slice(20, 25),) * ndim] = 1
        mask[(slice(30, 38),) * ndim] = 2
        assert crop_bbox(mask, pad=4, iterations=0, binary=True) == (slice(16, 42),) * ndim
        assert crop_bbox(mask, pad=4, iterations=0, binary=True, get_biggest=True) == (slice(26, 42),) * ndim

    def test_make_square(self, ndim):
        _, box = BOXES[ndim]
        bbox = tuple(s.start for s in box) + tuple(s.stop for s in box)
        got = make_square(bbox, (200,) * ndim)
        assert {got[i + ndim] - got[i] for i in range(ndim)} == {30}


@pytest.mark.parametrize("image", [np.ones((12, 15)), np.ones((12, 15, 3))])
@pytest.mark.parametrize("point", [(-9, 4), (4, -9), (-9, -9), (30, 4), (4, 30), (30, -9), (-2, 4), (13, 16)])
def test_patches_outside_the_image_are_empty(image, point):
    patches, slices = extract_patches(image, [point, (5, 5)], 3, fill_value=-1)
    assert (patches[0] == -1).all() and (patches[1] == 1).all()
    assert image[slices[0]].size == 0


# ---------------------------------------------------------------------------
# diameters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dt", [None, np.zeros((9, 9), np.float32)])
def test_diameters_of_an_empty_mask(dt):
    empty = np.zeros((9, 9), np.int32)
    assert diameters(empty, dt=dt) == 0
    assert diameters(empty, dt=dt, return_length=True) == (0, 0)
    assert diameters(empty, dt=dt, pill=True) == (0, 0)
