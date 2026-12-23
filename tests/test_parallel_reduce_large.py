"""Threaded reductions and split and rebuilt arrays must match NumPy for every shape and axis."""

import numpy as np
import pytest

from ocdkit.array import parallel_reduce, reconstruct_array, split_array

# At least 1,048,576 elements each: smaller arrays never reach the threads.
SHAPES = [(2 ** 21,), (2048, 1024), (8, 512, 512), (2, 4, 512, 512)]
CASES = [(shape, axis) for shape in SHAPES for axis in [*range(len(shape)), -1]]


@pytest.fixture(scope="module")
def arrays():
    rng = np.random.default_rng(0)
    return {shape: rng.integers(0, 2 ** 16, shape, dtype=np.uint16) for shape in SHAPES}


class TestLargeReduce:
    @pytest.mark.parametrize("op", ["sum", "mean", "max", "min"])
    @pytest.mark.parametrize("shape, axis", CASES)
    def test_matches_numpy(self, arrays, shape, axis, op):
        got = parallel_reduce(arrays[shape], op, axis=axis)
        expected = getattr(np, op)(arrays[shape], axis=axis)
        assert got.shape == expected.shape and got.dtype == expected.dtype
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    @pytest.mark.parametrize("shape, axis", CASES)
    def test_dtype_and_callable(self, arrays, shape, axis):
        got = parallel_reduce(arrays[shape], np.sum, axis=axis, dtype=np.float32)
        expected = np.sum(arrays[shape], axis=axis, dtype=np.float32)
        assert got.shape == expected.shape and got.dtype == np.float32
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    @pytest.mark.parametrize("shape", [(1000, 1000), (1100, 1100)])     # under and over the limit
    def test_same_shape_on_both_sides_of_the_limit(self, shape):
        got = parallel_reduce(np.ones(shape, np.float32), "mean", axis=0)
        np.testing.assert_array_equal(got, np.ones(shape[1]))


class TestSplitAndRebuild:
    @pytest.mark.parametrize("shape, parts", [
        ((7,), (3,)), ((4, 5), (1, 2)), ((4, 5), (2, 3)), ((4, 5), (3, 1)),
        ((4, 4, 6), (2, 2, 3)), ((4, 4, 6), 2), ((5, 4, 7), (2, 3, 4)), ((5, 1, 7), (1, 1, 1)),
        ((3, 4, 5, 6), (2, 3, 1, 4)), ((3, 4, 5, 6), 2),
    ])
    def test_every_axis(self, shape, parts):
        array = np.arange(np.prod(shape)).reshape(shape)
        rebuilt = reconstruct_array(split_array(array, parts))
        assert rebuilt.shape == shape
        np.testing.assert_array_equal(rebuilt, array)

    @pytest.mark.parametrize("shape", [(7,), (5, 4), (4, 5, 6), (3, 4, 5, 6)])
    def test_int_parts_on_one_axis(self, shape):
        array = np.arange(np.prod(shape)).reshape(shape)
        for axis in [*range(len(shape)), -1]:
            parts = split_array(array, 2, axes=axis)
            assert len(parts) == 2
            for part, expected in zip(parts, np.array_split(array, 2, axis=axis)):
                np.testing.assert_array_equal(part, expected)
            np.testing.assert_array_equal(reconstruct_array(parts, axes=axis), array)

    def test_int_parts_on_some_axes(self):
        array = np.arange(4 * 5 * 6).reshape(4, 5, 6)
        parts = split_array(array, 3, axes=(2, 0))
        assert [len(parts), len(parts[0])] == [3, 3]
        np.testing.assert_array_equal(reconstruct_array(parts, axes=(2, 0)), array)

    def test_leading_axes_need_no_axes_argument(self):
        array = np.arange(4 * 5 * 6).reshape(4, 5, 6)
        np.testing.assert_array_equal(reconstruct_array(split_array(array, (2, 3), axes=(0, 1))), array)
