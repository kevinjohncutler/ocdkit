"""N-color groups are computed in the page: the worker's results, a segmentation
shown in N-color mode, and what happens when the mask changes meanwhile."""
from __future__ import annotations

import base64

import numpy as np
import pytest

ndimage = pytest.importorskip("scipy.ndimage")


def _cells(shape, spacing=14, reach=5, seed=0):
    """Touching cells of random shape, numbered with gaps. A large ``reach``
    leaves no background."""
    rng = np.random.default_rng(seed)
    count = shape[0] * shape[1] // spacing ** 2
    seeds = np.zeros(shape, np.uint32)
    seeds[rng.integers(0, shape[0], count), rng.integers(0, shape[1], count)] = 3 * np.arange(1, count + 1)
    distance, nearest = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    return np.where(distance <= reach, seeds[tuple(nearest)], 0).astype(np.uint32)


def _color(page, mask):
    h, w = mask.shape
    out = page.evaluate(
        """async ([b64, w, h]) => {
             const labels = ViewerState.uint32FromBase64(b64);
             const { colors, n } = await ViewerNColor.color(labels, w, h);
             return { colors: ViewerState.base64FromUint8(colors), n, kept: labels.length === w * h };
           }""", [base64.b64encode(mask.tobytes()).decode(), w, h])
    assert out["kept"]  # the caller's array is copied, not handed over
    return np.frombuffer(base64.b64decode(out["colors"]), np.uint8).reshape(h, w), out["n"]


def _check_groups(mask, groups):
    """One group per cell, none for background, and touching cells differ. (The
    engine's cleanup step can drop a contact one pixel long.)"""
    assert np.array_equal(groups > 0, mask > 0)
    cells = np.unique(np.stack([mask[mask > 0], groups[mask > 0]]), axis=1)
    assert cells.shape[1] == np.unique(mask[mask > 0]).size
    group = dict(cells.T.tolist())
    pairs = []
    for a, b in ((mask[1:], mask[:-1]), (mask[:, 1:], mask[:, :-1])):
        touching = (a != b) & (a > 0) & (b > 0)
        pairs.append(np.sort(np.stack([a[touching], b[touching]], axis=1), axis=1))
    pairs, length = np.unique(np.concatenate(pairs), axis=0, return_counts=True)
    assert not [(a, b) for a, b in pairs[length > 1].tolist() if group[a] == group[b]]


@pytest.mark.parametrize("reach", [5, 99], ids=["cells", "no background"])
def test_groups_separate_touching_cells(page, reach):
    mask = _cells((150, 230), reach=reach)
    groups, n = _color(page, mask)
    _check_groups(mask, groups)
    assert groups.max() == n <= 5


def test_empty_mask(page):
    groups, n = _color(page, np.zeros((40, 60), np.uint32))
    assert n == 0 and not groups.any()


def _page_masks(page):
    """What the page shows, and the cell labels it keeps while N-color is on."""
    shown, cells, w, h = page.evaluate(
        "() => [Array.from(maskValues), nColorInstanceMask && Array.from(nColorInstanceMask), imgWidth, imgHeight]")
    return np.reshape(shown, (h, w)), None if cells is None else np.reshape(cells, (h, w))


def test_segmentation_is_colored_in_the_page(page):
    requests = []
    page.on("request", lambda r: requests.append(r.url))
    with page.expect_response("**/api/segment") as response:
        page.evaluate("() => { window.__done = runSegmentation(); }")
    page.evaluate("() => window.__done")
    payload = response.value.json()
    mask = np.frombuffer(base64.b64decode(payload["mask"]), np.uint32).reshape(payload["height"], payload["width"])
    assert mask.any() and "nColorMask" not in payload
    shown, cells = _page_masks(page)
    assert np.array_equal(cells, mask)
    _check_groups(mask, shown)

    # off brings the labels back, and on colors them the same way again
    page.evaluate("() => toggleColorMode()")
    assert np.array_equal(_page_masks(page)[0], mask)
    page.evaluate("() => toggleColorMode()")
    page.wait_for_function("() => nColorActive")
    assert np.array_equal(_page_masks(page)[0], shown)
    assert not [url for url in requests if "ncolor" in url]


def _load_labels(page, mask):
    """Put ``mask``, cropped to the open image, on the page with N-color off."""
    w, h = page.evaluate("() => [imgWidth, imgHeight]")
    full = np.zeros((h, w), np.uint32)
    part = mask[:h, :w]
    full[:part.shape[0], :part.shape[1]] = part
    page.evaluate("""(b64) => { nColorActive = false; nColorInstanceMask = null;
                                applySegmentationMask({ mask: b64 }); }""",
                  base64.b64encode(full.tobytes()).decode())
    return full


def test_edit_while_coloring_is_kept(page):
    mask = _load_labels(page, _cells((120, 120)))
    page.evaluate("""async () => {
        const first = showNColorGroups(), second = showNColorGroups();
        for (let y = 0; y < 30; y += 1) maskValues.fill(9999, y * imgWidth, y * imgWidth + 30);
        await Promise.all([first, second]);
    }""")
    mask[:30, :30] = 9999
    shown, cells = _page_masks(page)
    assert np.array_equal(cells, mask)
    _check_groups(mask, shown)


def test_missing_worker_leaves_the_labels_alone(browser, viewer_server):
    context = browser.new_context()
    page = context.new_page()
    page.route("**/ncolor-worker.js", lambda route: route.abort())
    page.goto(viewer_server["url"])
    page.wait_for_load_state("networkidle", timeout=10000)
    mask = _load_labels(page, _cells((120, 120)))
    assert page.evaluate("() => showNColorGroups()") is False
    assert np.array_equal(_page_masks(page)[0], mask)

    # the next call starts a new worker
    page.unroute("**/ncolor-worker.js")
    assert page.evaluate("() => showNColorGroups()") is True
    _check_groups(mask, _page_masks(page)[0])
    context.close()
