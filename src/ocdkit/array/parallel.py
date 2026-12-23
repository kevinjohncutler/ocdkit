"""Threaded numpy reductions and copies.

NumPy's C-level reductions (``np.sum``, ``np.max``, etc.) and assignment
release the GIL, so a ``ThreadPoolExecutor`` that splits the array along a
non-reduction axis gives true parallelism without dask, numba, or any
other dependency. On a 20-core machine this gives a ~5x speedup on
``sum``/``mean`` of a 1 GB ``uint16`` stack and ~2x on full reads from a
``np.memmap``.

Strip splitting prefers axis 1 (typical Y) when the reduction is over
axis 0 (typical Z/channel), keeping each worker's slice contiguous in
the inner X dimension for cache friendliness.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Union

from .imports import *


_REDUCTIONS = {
    "sum":  np.sum,
    "mean": np.mean,
    "max":  np.max,
    "min":  np.min,
}


def _pick_split_axis(arr_shape: tuple, reduce_axis: int) -> Optional[int]:
    """Choose which axis to split work across, or None if there is none (1D input).

    Avoid the reduction axis (workers must each see all values along it)
    and the innermost axis (splitting it produces non-contiguous strips
    that thrash the cache), unless the innermost one is all that is left,
    as in a 2D array reduced along axis 0. Among the remaining axes pick
    the largest so each worker gets roughly equal work.
    """
    axes = [i for i in range(len(arr_shape)) if i != reduce_axis]
    outer = [i for i in axes if i < len(arr_shape) - 1]
    return max(outer or axes, key=lambda i: arr_shape[i], default=None)


# Cap default n_threads at this value.  NumPy reductions on uint16/float
# stacks are memory-bandwidth-bound past ~8-16 threads — extra workers
# just contend for DRAM channels and scheduler slots.  Measured on a
# (32, 2000, 2000) uint16 stack (256 MB):
#
#                    M-series (20-core)        Threadripper (128-core)
#   op       n=8     n=16    n=cpu_count       n=8     n=16    n=cpu_count
#   sum      14.9    13.5    13.5 (= n=20)     15.4    15.0    27.8
#   max       3.6     3.5     3.5 (= n=20)      7.6     7.4    22.6
#   min       3.6     3.8     5.7 (= n=20)      7.8     7.3    23.2
#
# So picking the unbounded ``cpu_count`` default is a 2-3x regression on
# a 128-core box for memory-bandwidth-bound reductions.  16 is the sweet
# spot across both classes of machine; explicit ``n_threads=`` overrides
# the cap when callers know their op is CPU-bound enough to use more.
_DEFAULT_N_THREADS_CAP = 16


def _resolve_n_threads(n_threads: Optional[int], n_items: int) -> int:
    """Cap thread count so each worker has at least one item to process,
    and so the default doesn't oversubscribe big-core hosts on
    bandwidth-bound work."""
    if n_threads is None:
        n_threads = min(os.cpu_count() or 1, _DEFAULT_N_THREADS_CAP)
    return max(1, min(n_threads, n_items))


def parallel_reduce(
    arr,
    op: Union[str, callable] = "sum",
    axis: int = 0,
    n_threads: Optional[int] = None,
    dtype=None,
):
    """Reduce *arr* along *axis* using threads.

    NumPy reductions release the GIL, so this scales near-linearly with
    cores for compute-bound reductions (``sum``, ``mean``) and modestly
    for bandwidth-bound ones (``max``, ``min``). Falls back to single
    ``np.{op}`` call when the array is too small to be worth splitting.

    Parameters
    ----------
    arr : numpy.ndarray (incl. ``np.memmap``)
        Input array.
    op : {'sum', 'mean', 'max', 'min'} or callable
        Reduction. A callable must accept ``(arr, axis=..., dtype=...)``
        and return the same shape as ``np.{op}(arr, axis=axis)``.
    axis : int
        Axis to reduce. Negative indices supported.
    n_threads : int, optional
        Defaults to ``os.cpu_count()``.
    dtype : numpy dtype, optional
        Accumulation dtype (forwarded to numpy where supported). Use
        ``np.float32`` for ``sum``/``mean`` of ``uint16`` to avoid
        overflow and to match downstream expectations.

    Returns
    -------
    numpy.ndarray
        Same shape as ``np.{op}(arr, axis=axis)``.
    """
    if isinstance(op, str):
        if op not in _REDUCTIONS:
            raise ValueError(f"unsupported op {op!r}; expected one of {list(_REDUCTIONS)}")
        op_fn = _REDUCTIONS[op]
    else:
        op_fn = op

    arr = np.asarray(arr) if not isinstance(arr, np.ndarray) else arr
    ndim = arr.ndim
    if axis < 0:
        axis += ndim

    kwargs = {"axis": axis}
    if dtype is not None:
        kwargs["dtype"] = dtype

    # A single call when there is nothing to split, and for tiny arrays, where threading
    # overhead would dominate.
    split_axis = _pick_split_axis(arr.shape, axis)
    if split_axis is None or arr.size < 1 << 20:  # < 1M elements
        return op_fn(arr, **kwargs)

    n = _resolve_n_threads(n_threads, arr.shape[split_axis])
    splits = np.array_split(np.arange(arr.shape[split_axis]), n)

    def _reduce_strip(idxs):
        slc = [slice(None)] * ndim
        slc[split_axis] = slice(int(idxs[0]), int(idxs[-1]) + 1)
        return op_fn(arr[tuple(slc)], **kwargs)

    with ThreadPoolExecutor(max_workers=n) as ex:
        partials = list(ex.map(_reduce_strip, splits))

    # Concatenate along the same axis we split on. The split_axis was at
    # position split_axis in the input; in the partial result that axis
    # has the same position (axis was reduced out, lower indices unchanged).
    out_axis = split_axis if split_axis < axis else split_axis - 1
    return np.concatenate(partials, axis=out_axis)


def parallel_copy(arr, n_threads: Optional[int] = None) -> np.ndarray:
    """Copy *arr* into a fresh contiguous numpy buffer using threads.

    Useful for materializing a ``np.memmap`` faster than ``np.array(mm)``
    by parallelizing page-fault-bound bulk copies. ~2x speedup at 1 GB.

    For arrays too small to benefit, falls back to ``np.array``.
    """
    arr = np.asarray(arr) if not isinstance(arr, np.ndarray) else arr

    if arr.size < 1 << 20:
        return np.array(arr)

    # Pick the largest axis that isn't the innermost (innermost is
    # contiguous; splitting it gives non-contiguous strips).
    if arr.ndim == 1:
        split_axis = 0
    else:
        split_axis = max(range(arr.ndim - 1), key=lambda i: arr.shape[i])

    n = _resolve_n_threads(n_threads, arr.shape[split_axis])
    splits = np.array_split(np.arange(arr.shape[split_axis]), n)

    out = np.empty(arr.shape, dtype=arr.dtype)

    def _copy_strip(idxs):
        slc = [slice(None)] * arr.ndim
        slc[split_axis] = slice(int(idxs[0]), int(idxs[-1]) + 1)
        slc = tuple(slc)
        out[slc] = arr[slc]

    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(_copy_strip, splits))

    return out
