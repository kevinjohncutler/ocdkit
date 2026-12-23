"""Label overlap metrics (IoU, average precision)."""

from .imports import *
from numba import njit
from scipy.optimize import linear_sum_assignment

from ..io.result import Result


def _check_labels(x, y):
    """The compiled loop does not check its indices, so check them here."""
    if x.shape != y.shape:
        raise ValueError(f"label arrays differ in shape: {x.shape} and {y.shape}")
    if min(x.min(initial=0), y.min(initial=0)) < 0:
        raise ValueError("label arrays contain negative labels")


@njit(cache=True)
def _count_pairs(x, y, overlap):
    for i, j in zip(x.ravel(), y.ravel()):
        overlap[i, j] += 1


def label_overlap(x, y):
    """Pixel overlap matrix between two label arrays of the same shape.

    Returns an ``(x.max()+1, y.max()+1)`` matrix where entry ``(i, j)``
    is the number of pixels that have label *i* in *x* and label *j* in *y*.
    """
    _check_labels(x, y)
    overlap = np.zeros((int(x.max(initial=0)) + 1, int(y.max(initial=0)) + 1), dtype=np.uint)
    _count_pairs(x, y, overlap)
    return overlap


def intersection_over_union(masks_true, masks_pred):
    """IoU matrix for all mask pairs in two label images.

    Returns an ``(N_true+1, N_pred+1)`` float array where row/column 0
    corresponds to the background label.
    """
    overlap = label_overlap(masks_true, masks_pred)
    n_pixels_pred = np.sum(overlap, axis=0, keepdims=True)
    n_pixels_true = np.sum(overlap, axis=1, keepdims=True)
    with np.errstate(invalid='ignore'):     # 0 / 0 for labels that are absent
        iou = overlap / (n_pixels_pred + n_pixels_true - overlap)
    iou[np.isnan(iou)] = 0.0
    return iou


def true_positive(iou, th):
    """Count true positives at IoU threshold *th* via linear sum assignment.

    Pass the matrix without its background row and column, i.e.
    ``intersection_over_union(masks_true, masks_pred)[1:, 1:]``. Otherwise the
    background counts as a match.
    """
    n_min = min(iou.shape[0], iou.shape[1])
    costs = -(iou >= th).astype(float) - iou / (2 * n_min)
    true_ind, pred_ind = linear_sum_assignment(costs)
    match_ok = iou[true_ind, pred_ind] >= th
    return match_ok.sum()


def average_precision(masks_true, masks_pred, thresholds=(0.5, 0.75, 0.9)):
    """Average precision ``tp / (tp + fp + fn)`` of predicted masks.

    Parameters
    ----------
    masks_true, masks_pred : ndarray
        Integer label arrays of the same shape, 0 for background. Labels may
        have gaps.
    thresholds : float or sequence of float
        IoU a pair of masks needs to count as a match.

    Returns
    -------
    Result with one value per threshold in each attribute:

    ap : ndarray
        Average precision, NaN when neither array has a mask.
    tp, fp, fn : ndarray
        Number of true positives, false positives, and false negatives.
    """
    _check_labels(masks_true, masks_pred)
    # Consecutive labels keep the matrix as small as the number of masks.
    masks_true, masks_pred = (fastremap.renumber(m)[0] for m in (masks_true, masks_pred))
    iou = intersection_over_union(masks_true, masks_pred)[1:, 1:]
    n_true, n_pred = iou.shape

    tp = np.array([true_positive(iou, th) for th in np.atleast_1d(thresholds)], dtype=int)
    fp, fn = n_pred - tp, n_true - tp
    with np.errstate(invalid='ignore'):
        ap = tp / (tp + fp + fn)
    return Result(ap=ap, tp=tp, fp=fp, fn=fn)
