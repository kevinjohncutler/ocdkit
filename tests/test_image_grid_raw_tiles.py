"""Raw float16 HDR tiles (``_RawF16Source``) for every image shape image_grid accepts.

A 2D (grayscale) item used to crash the encode on its background thread
(``a[..., :3]`` sliced columns, not channels), so its ``hires``/``rawdisp``
attachments never landed, the endpoint answered 204 forever, and the cell
rendered blank in every frontend.
"""
import re
import struct
import time
import urllib.request

import numpy as np
import pytest

from ocdkit.plot.image_grid import _RawF16Source


def _decode(b):
    w, h = struct.unpack("<II", b[:8])
    return np.frombuffer(b[8:], np.float16).reshape(h, w, 4)


@pytest.mark.parametrize("shape", [(12, 20), (12, 20, 1), (12, 20, 3), (12, 20, 4)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_raw_f16_source_shapes(shape, dtype):
    a = np.random.default_rng(0).random(shape).astype(dtype)
    px = _decode(_RawF16Source(a).get_bytes())
    assert px.shape == (12, 20, 4)
    alpha = a[..., 3] if shape[2:] == (4,) else np.ones((12, 20))
    np.testing.assert_allclose(px[..., 3], alpha, atol=1e-3)
    ref = (a if a.ndim == 2 else a[..., 0]) * alpha        # (premultiplied)
    np.testing.assert_allclose(px[..., 0], ref, atol=1e-3)
    if a.ndim == 2 or a.shape[-1] == 1:
        np.testing.assert_array_equal(px[..., 0], px[..., 1])
        np.testing.assert_array_equal(px[..., 0], px[..., 2])


def test_raw_f16_source_downsample_2d():
    a = np.random.default_rng(1).random((16, 24))
    px = _decode(_RawF16Source(a, downsample=4).get_bytes())
    assert px.shape == (4, 6, 4)


def test_image_grid_2d_hires_attachment_lands():
    """End to end: every hires/rawdisp URL of a grid with 2D items serves 200."""
    from ocdkit.plot import image_grid

    g = np.random.default_rng(2).random((32, 48))
    fig = image_grid([[g, g.astype(np.float32), np.dstack([g] * 3)]])
    b = fig._repr_mimebundle_()
    html = (b[0] if isinstance(b, tuple) else b)["text/html"]
    urls = sorted(set(re.findall(r"http://127\.0\.0\.1:\d+/attach/[0-9a-f]+/(?:hires|rawdisp)\d+", html)))
    assert urls, "expected hires/rawdisp attachment URLs in the grid HTML"
    pending = set(urls)
    deadline = time.time() + 20
    while pending and time.time() < deadline:
        for u in list(pending):
            with urllib.request.urlopen(u, timeout=5) as r:
                if r.status == 200 and r.read():
                    pending.discard(u)
        time.sleep(0.2)
    assert not pending, f"attachments never landed (204 forever): {sorted(pending)}"
