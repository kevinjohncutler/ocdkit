"""Label links, contour paths, hysteresis regions, and 3D skeletons."""
from itertools import product

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from skimage.filters import apply_hysteresis_threshold

from ocdkit.array import (
    get_contour, get_neigh_inds, get_neighbors, hysteresis_threshold, kernel_setup,
    masks_to_affinity, nd_grid_hypercube_labels, skeletonize,
)
from ocdkit.measure import get_medoids


def _affinity(masks, links=None):
    coords = np.nonzero(masks)
    k = kernel_setup(masks.ndim)
    neighbors = get_neighbors(coords, k.steps, masks.ndim, masks.shape)
    graph = masks_to_affinity(masks, coords, k.steps, k.inds, k.idx, k.fact, k.sign,
                              masks.ndim, neighbors=neighbors, links=links)
    return graph, coords, neighbors, k


def _random_labels(rng, shape, n):
    """Touching blobs with background between some of them."""
    noise = gaussian_filter(rng.standard_normal(shape), 1.2)
    cells = rng.integers(1, n + 1, tuple(s // 5 + 1 for s in shape))
    for ax in range(len(shape)):
        cells = np.repeat(cells, 5, axis=ax)
    cells = cells[tuple(slice(0, s) for s in shape)]
    return np.where(noise > -0.1, cells, 0).astype(np.int32)


# ---------------------------------------------------------------------------
# links
# ---------------------------------------------------------------------------

class TestLinks:
    def test_link_does_not_join_another_cell_to_background(self):
        masks = np.zeros((12, 12), np.int32)
        masks[1:4, 1:4], masks[1:4, 4:7], masks[7:10, 7:10] = 1, 2, 5
        plain, coords, _, _ = _affinity(masks)
        linked, _, _, _ = _affinity(masks, {(1, 2)})
        unlinked = masks[coords] == 5
        assert np.array_equal(linked[:, unlinked], plain[:, unlinked])
        assert (linked != plain).any()

    @pytest.mark.parametrize("shape", [(40, 40), (12, 14, 16)])
    @pytest.mark.parametrize("top", [12, 70_000, 2**31 - 1])
    @pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
    def test_matches_pair_check(self, shape, top, dtype):
        rng = np.random.default_rng(top % 1000)
        lut = np.concatenate([[0], np.sort(rng.choice(np.arange(1, 13) * (top // 12), 12, replace=False))])
        masks = lut[_random_labels(rng, shape, 12)].astype(dtype)
        links = {tuple(int(v) for v in rng.choice(lut[1:6], 2, replace=False)) for _ in range(5)}
        graph, _, neighbors, k = _affinity(masks, links)
        plain, _, _, _ = _affinity(masks)

        near = masks[tuple(neighbors)].astype(np.int64)
        here = near[k.idx]
        expected = plain.copy()
        for a, b in links:
            expected |= ((near == a) & (here == b)) | ((near == b) & (here == a))
        assert np.array_equal(graph, expected)


# ---------------------------------------------------------------------------
# contours
# ---------------------------------------------------------------------------

def _walk_contours(labels, graph, coords, neighbors, cardinal_only):
    """The contour rule in plain Python: start at the label's pixel with the
    fewest connections, then keep taking the allowed step to an unvisited
    boundary pixel that points most to the right."""
    k = kernel_setup(2)
    _, neigh, _ = get_neigh_inds(neighbors, coords, labels.shape)
    allowed = np.concatenate(k.inds[1:2] if cardinal_only else k.inds[1:])
    csum = graph.sum(0)
    labs = labels[coords]
    paths = []
    for label in np.unique(labs):
        pixels = np.flatnonzero(labs == label)
        at = pixels[np.argmin(csum[pixels])]
        path = []
        # A path that leaves its label through links and outgrows it is dropped.
        while len(path) <= len(pixels):
            path.append(int(at))
            options = [
                (int(k.steps[s] @ k.steps[3]), s) for s in sorted(allowed)
                if graph[s, at] and neigh[s, at] > -1 and csum[neigh[s, at]] < 8
                and neigh[s, at] not in path
            ]
            if not options:
                paths.append(path)
                break
            at = neigh[min(options)[1], at]
    return paths


class TestContourPaths:
    @pytest.mark.parametrize("cardinal_only", [True, False])
    @pytest.mark.parametrize("links", [None, {(1, 2), (3, 4), (5, 6), (2, 7)}])
    @pytest.mark.parametrize("seed", range(4))
    def test_paths_follow_the_rule(self, seed, links, cardinal_only):
        labels = _random_labels(np.random.default_rng(seed), (40, 45), 20)
        graph, coords, neighbors, _ = _affinity(labels, links)
        order, paths, found = get_contour(labels, graph, coords=coords, neighbors=neighbors,
                                          cardinal_only=cardinal_only)
        expected = _walk_contours(labels, graph, coords, neighbors, cardinal_only)
        assert [[int(i) for i in p] for p in paths] == expected
        assert np.array_equal(found, np.unique(labels[labels > 0]))
        for path in expected if links is None else []:
            assert np.array_equal(order[tuple(c[path] for c in coords)], np.arange(1, len(path) + 1))

    def test_work_does_not_grow_with_label_count(self):
        """Every pixel is read for its own label only."""
        import time
        labels = nd_grid_hypercube_labels((768, 768), 8)       # 9,216 labels
        graph, coords, neighbors, _ = _affinity(labels)
        get_contour(labels[:16, :16], *_affinity(labels[:16, :16])[:3])   # compile
        start = time.perf_counter()
        _, paths, _ = get_contour(labels, graph, coords=coords, neighbors=neighbors)
        assert len(paths) == 96 ** 2
        # About 0.05 s. Scanning the image for each label takes several seconds.
        assert time.perf_counter() - start < 1.5


# ---------------------------------------------------------------------------
# hysteresis
# ---------------------------------------------------------------------------

def _snake(n):
    """One path that runs through every second row of an n x n image."""
    img = np.zeros((n, n), np.float32)
    img[::2] = 0.6
    img[1::4, -1] = 0.6
    img[3::4, 0] = 0.6
    img[0, 0] = 1.0
    return img


class TestHysteresisRegions:
    @pytest.mark.parametrize("shape", [(50, 60), (14, 18, 16)])
    def test_batch_items_stay_separate(self, shape):
        rng = np.random.default_rng(0)
        batch = np.stack([gaussian_filter(rng.standard_normal(shape), 1.5) for _ in range(2)])
        batch = (batch / batch.std()).astype(np.float32)
        got = hysteresis_threshold(torch.from_numpy(batch)[:, None], 0.3, 1.2)
        assert got.dtype == torch.bool
        for item, ref in zip(got[:, 0].numpy(), batch):
            assert np.array_equal(item, apply_hysteresis_threshold(ref, 0.3, 1.2))

    def test_seed_does_not_reach_the_next_batch_item(self):
        img = torch.full((2, 1, 6, 6), 0.6)
        img[0, 0, 2, 2] = 1.0
        got = hysteresis_threshold(img, 0.5, 0.9)
        assert got[0].all() and not got[1].any()

    def test_long_path(self):
        import time
        img = _snake(257)
        start = time.perf_counter()
        got = hysteresis_threshold(img[None, None], 0.5, 0.9)
        # About 1 ms. Growing by one pixel per pass takes several seconds.
        assert time.perf_counter() - start < 1.0
        assert np.array_equal(got[0, 0].numpy(), img > 0.5)

    def test_low_above_high_keeps_every_high_pixel(self):
        img = np.random.default_rng(1).random((1, 1, 30, 30), np.float32)
        assert np.array_equal(hysteresis_threshold(img, 0.9, 0.5).numpy(), img > 0.5)

    def test_needs_batch_and_channel_axes(self):
        with pytest.raises(ValueError):
            hysteresis_threshold(np.zeros((8, 8), np.float32), 0.5, 0.9)

    @pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
    def test_result_stays_on_the_input_device(self):
        img = torch.from_numpy(_snake(33))[None, None]
        got = hysteresis_threshold(img.to("mps"), 0.5, 0.9)
        assert got.device.type == "mps"
        assert torch.equal(got.cpu(), img > 0.5)


# ---------------------------------------------------------------------------
# 3D skeletons
# ---------------------------------------------------------------------------

def test_skeleton_and_medoids_of_a_volume():
    labels = np.zeros((14, 26, 26), np.int32)
    labels[2:9, 2:9, 2:22] = 3
    labels[2:9, 14:21, 2:22] = 7
    labels[12, 12, 24] = 9                      # vanishes with its boundary, so it is put back
    skeleton = skeletonize(labels)
    on = skeleton > 0
    assert np.array_equal(skeleton[on], labels[on])
    assert set(np.unique(skeleton)) == {0, 3, 7, 9}
    assert on.sum() < (labels > 0).sum() / 10

    medoids, found = get_medoids(labels)
    assert sorted(found) == [3, 7, 9]
    for point, label in zip(medoids, found):
        assert labels[tuple(point)] == label

    dt = (labels > 0) * 2.0
    assert set(np.unique(skeletonize(labels, dt=dt))) <= {0, 3, 7, 9}
