"""ocdkit.segmentation: labels -> flow and distance -> labels, in 2D and 3D."""
import subprocess
import sys

import numpy as np
import pytest
import torch

from ocdkit import segmentation as seg


def balls(dim, side=16, n=3, r=6):
    """n**dim balls that nearly touch, labeled 1, 2, ..."""
    grid = np.indices((side * n,) * dim)
    inside = sum((g % side - side / 2 + .5) ** 2 for g in grid) < r ** 2
    index = np.ravel_multi_index(tuple(g // side for g in grid), (n,) * dim)
    return np.where(inside, index + 1, 0).astype(np.int32)


def fields(labels):
    r = seg.masks_to_flows(labels, use_gpu=False, omni=True, dim=labels.ndim)
    return np.asarray(r.mu, np.float32) * 5, np.where(labels > 0, np.asarray(r.T), -5).astype(np.float32)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("options", [{}, {"cluster": True}, {"affinity_seg": True}], ids=["euler", "cluster", "affinity"])
def test_labels_survive_the_round_trip(dim, options):
    labels = balls(dim)
    flow, dist = fields(labels)
    masks = seg.compute_masks(flow, dist, dim=dim, **options)[0]
    assert masks.max() == labels.max()
    for i in range(1, labels.max() + 1):
        inside = masks[labels == i]
        best = np.bincount(inside).argmax()
        assert best > 0 and (inside == best).sum() / ((masks == best) | (labels == i)).sum() > .85


def test_more_cells_than_16_bits_hold():
    n = 270                                     # 72,900 one-pixel cells, each its own end point
    mask = np.zeros((2 * n, 2 * n), bool)
    mask[::2, ::2] = True
    p = np.indices(mask.shape).astype(np.float32)
    labels, _ = seg.get_masks(p, None, np.full(mask.shape, 20, np.float32), mask, None)
    assert len(np.unique(labels[mask])) == n * n and not labels[~mask].any()


def test_nothing_found():
    masks = seg.compute_masks(np.zeros((2, 32, 32), np.float32), np.full((32, 32), -5, np.float32))[0]
    assert masks.shape == (32, 32) and not masks.any()


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="no GPU")
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("affinity_seg", [False, True])
def test_gpu_gives_the_same_cells(dim, affinity_seg):
    flow, dist = fields(balls(dim))
    cpu, gpu = (seg.compute_masks(flow, dist, dim=dim, affinity_seg=affinity_seg, use_gpu=g)[0] for g in (False, True))
    assert cpu.max() == gpu.max() and ((cpu > 0) == (gpu > 0)).mean() > .999


def test_import_leaves_the_log_output_alone():
    code = """import logging; before = logging.getLogger().handlers[:], logging.getLogger().level
from ocdkit.segmentation import masks, flows, affinity
assert (logging.getLogger().handlers, logging.getLogger().level) == before, logging.getLogger().handlers"""
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr[-2000:]
