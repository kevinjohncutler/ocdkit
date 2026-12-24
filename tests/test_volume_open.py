"""Phase A: server-side volume detection in the open-image flow.

A 3-D (Z, Y, X) stack is detected as a volume, stored whole, and exposed to the
2D pipeline one slice at a time; config carries volume metadata and a slice route
serves individual planes for 2.5D navigation.
"""
import base64
import gzip
import io

import numpy as np
import pytest

pytest.importorskip("imageio")
tifffile = pytest.importorskip("tifffile")
from imageio import v2 as imageio

from ocdkit.viewer.exceptions import BadRequest
from ocdkit.viewer.session import SESSION_MANAGER


def _write_volume(tmp_path, shape=(20, 40, 40)):
    p = tmp_path / "vol.tif"
    arr = (np.random.default_rng(0).random(shape) * 1000).astype(np.uint16)
    tifffile.imwrite(str(p), arr)
    return p


def test_volume_detected_and_metadata(tmp_path):
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, _write_volume(tmp_path, (20, 40, 40)))
    cfg = SESSION_MANAGER.build_config(state, embed_image=False)
    assert cfg["isVolume"] is True
    assert cfg["volumeDepth"] == 20
    assert cfg["currentSlice"] == 10          # middle slice
    assert (cfg["width"], cfg["height"]) == (40, 40)
    assert state.current_volume.shape == (20, 40, 40)
    # the 2D view shows the middle slice
    assert state.current_image.shape == (40, 40)


def _voxel_size(tmp_path, name, **tags):
    """The voxel size in the page's config, for a volume file written with these options."""
    path = tmp_path / name
    tifffile.imwrite(str(path), np.zeros((10, 16, 16), np.uint16), **tags)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    return SESSION_MANAGER.build_config(state, embed_image=False)["voxelSize"]


def _imagej(axes="ZYX", **tags):
    return dict(imagej=True, metadata={"axes": axes, "spacing": 0.5, "unit": "um"}, **tags)


def _ome(axes="ZYX", x=0.1, z=0.5, **units):
    return dict(metadata={"axes": axes, "PhysicalSizeX": x, "PhysicalSizeY": x, "PhysicalSizeZ": z, **units})


@pytest.mark.parametrize("name, tags", [
    ("imagej.tif", _imagej(resolution=(10, 10))),
    ("no_axis_names.tif", _imagej(None, resolution=(10, 10))),
    ("size.ome.tif", _ome()),
    ("no_axis_names.ome.tif", _ome(None)),
    ("units.ome.tif", _ome(x=100, PhysicalSizeXUnit="nm", PhysicalSizeYUnit="nm")),
])
def test_voxel_size_of_the_file(tmp_path, name, tags):
    z, y, x = _voxel_size(tmp_path, name, **tags)
    assert (z / x, y / x) == pytest.approx((5, 1))


@pytest.mark.parametrize("name, tags", [
    ("plain.tif", {}),
    ("no_pixel_size.tif", _imagej()),
    ("time_lapse.tif", _imagej("TYX", resolution=(10, 10))),
    ("time_lapse.ome.tif", _ome("TYX")),
    ("zero.ome.tif", _ome(z=0)),
    ("nan.ome.tif", _ome(z="nan")),
    ("huge.ome.tif", _ome(PhysicalSizeZUnit="mm")),
    ("unknown_unit.ome.tif", _ome(PhysicalSizeZUnit="pixel")),
])
def test_no_voxel_size_without_a_usable_one(tmp_path, name, tags):
    assert _voxel_size(tmp_path, name, **tags) is None


def test_2d_image_not_volume(tmp_path):
    p = tmp_path / "img.tif"
    tifffile.imwrite(str(p), (np.random.default_rng(1).random((48, 48)) * 255).astype(np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    cfg = SESSION_MANAGER.build_config(state, embed_image=False)
    assert cfg["isVolume"] is False
    assert state.current_volume is None


@pytest.mark.parametrize("shape", [(1, 8, 30), (8, 30, 1), (1, 8, 30, 1), (5, 8, 30, 1), (1, 5, 8, 30)])
def test_a_single_channel_is_no_axis(tmp_path, shape):
    path, data = tmp_path / "one.tif", np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    tifffile.imwrite(path, data, photometric="minisblack", metadata={"axes": "QQYXS"[-len(shape):]}
                     if shape[-1] == 1 else {"axes": "TZYX"[-len(shape):]})
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    assert (config["isVolume"], config["isRgb"]) == (5 in shape, False)
    assert (config["width"], config["height"]) == (30, 8)
    assert np.array_equal(state.source_u16, np.rint(data.squeeze() * (65535 / data.max())))


def test_rgb_image_not_volume(tmp_path):
    p = tmp_path / "rgb.tif"
    tifffile.imwrite(str(p), (np.random.default_rng(2).random((40, 40, 3)) * 255).astype(np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    cfg = SESSION_MANAGER.build_config(state, embed_image=False)
    assert cfg["isVolume"] is False


def test_slice_route_returns_png_and_tracks_index(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_volume_slice
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, _write_volume(tmp_path, (12, 32, 32)))
    resp = api_volume_slice(state.session_id, z=5)
    assert resp.media_type == "image/png"
    img = np.asarray(imageio.imread(io.BytesIO(resp.body)))
    assert img.shape == (32, 32)
    assert state.volume_slice == 5            # slice index tracked on the session
    # out-of-range clamps
    api_volume_slice(state.session_id, z=999)
    assert state.volume_slice == 11


def test_volume_bundle_intensity_only(tmp_path):
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, _write_volume(tmp_path, (10, 24, 24)))
    bundle = SESSION_MANAGER.encode_volume_bundle(state)
    assert bundle["meta"] == {"dim": 3, "axes": ["t", "y", "x"],
                              "depth": 10, "height": 24, "width": 24}
    assert "mask" not in bundle           # intensity-only until segmentation
    img = bundle["image"]
    raw = gzip.decompress(base64.b64decode(img["b64"]))
    arr = np.frombuffer(raw, dtype=np.dtype(img["dtype"])).reshape(img["shape"])
    assert arr.shape == (10, 24, 24)
    np.testing.assert_array_equal(arr, state.current_volume)


def test_volume_bundle_none_for_2d(tmp_path):
    p = tmp_path / "img.tif"
    tifffile.imwrite(str(p), (np.random.default_rng(3).random((30, 30)) * 255).astype(np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    assert SESSION_MANAGER.encode_volume_bundle(state) is None


def test_auto_mask_from_sidecar(tmp_path):
    vol = _write_volume(tmp_path, (10, 24, 24))            # writes vol.tif
    masks = np.zeros((10, 24, 24), np.uint8)
    masks[2:6, 4:10, 4:10] = 3
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), masks)   # *_masks sidecar
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    assert state.current_mask_volume is not None
    assert state.current_mask_volume.shape == (10, 24, 24)
    bundle = SESSION_MANAGER.encode_volume_bundle(state)
    assert "mask" in bundle
    m = bundle["mask"]
    arr = np.frombuffer(gzip.decompress(base64.b64decode(m["b64"])),
                        dtype=np.dtype(m["dtype"])).reshape(m["shape"])
    assert arr.shape == (10, 24, 24) and int(arr.max()) >= 1   # bundle mask = ncolor groups


def test_open_mask_route_and_shape_mismatch(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_open_mask
    from ocdkit.viewer.schemas import OpenMaskPayload
    vol = _write_volume(tmp_path, (8, 20, 20))            # no sidecar this dir
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    assert state.current_mask_volume is None
    good = tmp_path / "m.tif"
    tifffile.imwrite(str(good), np.ones((8, 20, 20), np.uint8))
    api_open_mask(OpenMaskPayload(sessionId=state.session_id, path=str(good)), state)
    assert state.current_mask_volume is not None
    bad = tmp_path / "bad.tif"
    tifffile.imwrite(str(bad), np.ones((4, 10, 10), np.uint8))
    with pytest.raises(Exception):
        api_open_mask(OpenMaskPayload(sessionId=state.session_id, path=str(bad)), state)


def test_mask_slice_route(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_mask_slice
    vol = _write_volume(tmp_path, (12, 32, 32))
    masks = np.zeros((12, 32, 32), np.uint8)
    masks[5, 8:16, 8:16] = 7
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), masks)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    # instance = identity labels
    resp_i = api_mask_slice(state.session_id, z=5, kind="instance")
    assert resp_i.headers["X-Mask-Width"] == "32" and resp_i.headers["X-Mask-Height"] == "32"
    arr_i = np.frombuffer(resp_i.body, dtype=np.dtype(resp_i.headers["X-Mask-Dtype"])).reshape(32, 32)
    assert int(arr_i.max()) == 7
    # default (group) = ncolor groups for display
    resp_g = api_mask_slice(state.session_id, z=5)
    arr_g = np.frombuffer(resp_g.body, dtype=np.dtype(resp_g.headers["X-Mask-Dtype"])).reshape(32, 32)
    assert int(arr_g.max()) >= 1
    cfg = SESSION_MANAGER.build_config(state, embed_image=False)
    assert cfg["hasVolumeMask"] is True


def test_set_mask_slice_roundtrip_and_create(tmp_path):
    vol = _write_volume(tmp_path, (6, 16, 16))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    assert state.current_mask_volume is None              # no sidecar here
    labels = np.zeros((16, 16), np.uint32)
    labels[2:5, 2:5] = 9
    SESSION_MANAGER.set_mask_slice(state, 3, labels.tobytes(), "uint32")   # creates the volume
    assert state.current_mask_volume.shape == (6, 16, 16)
    data, w, h, dtype = SESSION_MANAGER.mask_slice(state, 3, kind="instance")
    back = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(h, w)
    assert int(back.max()) == 9
    b = SESSION_MANAGER.encode_volume_bundle(state)        # bundle = ncolor groups for the 3D render
    m = b["mask"]
    marr = np.frombuffer(gzip.decompress(base64.b64decode(m["b64"])),
                         dtype=np.dtype(m["dtype"])).reshape(m["shape"])
    assert marr.shape == (6, 16, 16) and int(marr.max()) >= 1


def test_orthogonal_slicing_dims(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_volume_slice
    vol = _write_volume(tmp_path, (10, 24, 30))           # D=10, H=24, W=30
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    shapes = {
        0: (24, 30),   # Z slice → (H, W)
        1: (10, 30),   # Y slice → (D, W)
        2: (10, 24),   # X slice → (D, H)
    }
    for axis, want in shapes.items():
        r = api_volume_slice(state.session_id, z=3, axis=axis)
        img = np.asarray(imageio.imread(io.BytesIO(r.body)))
        assert img.shape == want, (axis, img.shape)
    cfg = SESSION_MANAGER.build_config(state, embed_image=False)
    assert cfg["volumeShape"] == [10, 24, 30]


def test_mask_slice_write_along_axis(tmp_path):
    vol = _write_volume(tmp_path, (8, 20, 16))           # D, H, W
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    labels = np.zeros((8, 16), np.uint32)               # Y-axis slice shape = (D, W)
    labels[1:4, 2:5] = 4
    SESSION_MANAGER.set_mask_slice(state, 7, labels.tobytes(), "uint32", axis=1)
    data, w, h, dtype = SESSION_MANAGER.mask_slice(state, 7, axis=1, kind="instance")
    arr = np.frombuffer(data, dtype=np.dtype(dtype)).reshape(h, w)
    assert arr.shape == (8, 16) and int(arr.max()) == 4
    assert int(state.current_mask_volume[:, 7, :].max()) == 4   # landed at y=7


def test_ncolor_groups_separate_adjacent_cells(tmp_path):
    """Two touching cells must get different ncolor groups (no shared color)."""
    vol = _write_volume(tmp_path, (5, 20, 20))   # depth>4 so it's read as a volume
    masks = np.zeros((5, 20, 20), np.uint8)
    masks[:, 4:10, 4:16] = 1          # cell 1
    masks[:, 10:16, 4:16] = 2         # cell 2 (touches cell 1 along y=10)
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), masks)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    g = SESSION_MANAGER.ensure_ncolor(state)
    assert g is not None
    g1 = int(np.unique(g[masks == 1])[0])
    g2 = int(np.unique(g[masks == 2])[0])
    assert g1 != g2 and g1 > 0 and g2 > 0     # adjacent cells → different groups


def test_ncolor_map_route(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_ncolor_map
    vol = _write_volume(tmp_path, (5, 20, 20))
    masks = np.zeros((5, 20, 20), np.uint8)
    masks[:, 4:10, 4:16] = 1
    masks[:, 10:16, 4:16] = 2
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), masks)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    groups = api_ncolor_map(state.session_id)["groups"]
    assert len(groups) >= 3
    assert groups[1] != groups[2] and groups[1] > 0 and groups[2] > 0   # adjacent labels differ


def test_paint_sphere_is_a_round_ball_not_a_diamond(tmp_path):
    """The 3D brush extrudes a true Euclidean ball: off-centre slices stay round
    (radius sqrt(R²-k²)), and the painted volume is far closer to a sphere than to
    the octahedral 'diamond' the old cityblock erosion produced."""
    vol = _write_volume(tmp_path, (15, 40, 40))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    R, cz, cy, cx = 6, 7, 20, 20
    yy, xx = np.mgrid[0:40, 0:40]
    fp = ((xx - cx) ** 2 + (yy - cy) ** 2) < R ** 2      # disk on the middle slice
    lab = SESSION_MANAGER.paint_sphere(state, cz, 0, 4, R, fp)   # group 4, radius R
    mv = state.current_mask_volume
    painted = mv == lab
    assert painted[cz].sum() > painted[cz + 4].sum() > painted[cz + 5].sum() > 0  # tapers
    # compare to the ideal sphere of radius R: a round ball overlaps it far better
    zz, yy3, xx3 = np.mgrid[0:15, 0:40, 0:40]
    sphere = ((zz - cz) ** 2 + (yy3 - cy) ** 2 + (xx3 - cx) ** 2) <= R ** 2
    iou = (painted & sphere).sum() / (painted | sphere).sum()
    assert iou > 0.7, f"ball IoU vs ideal sphere too low: {iou:.2f}"
    # an octahedral diamond of the same extent would score much worse
    diamond = (np.abs(zz - cz) + np.abs(yy3 - cy) + np.abs(xx3 - cx)) <= R
    assert iou > (painted & diamond).sum() / (painted | diamond).sum()
    assert int(mv[0].max()) == 0                         # beyond radius: untouched


def test_3d_brush_extrudes_every_section_not_just_the_widest(tmp_path):
    """A non-uniform stroke (a deep overlap blob + a separate dab) must extrude in
    z EVERYWHERE, not only under the widest part — the bug where thin sections drew
    only a 2D circle because the core was thresholded at the global max depth."""
    vol = _write_volume(tmp_path, (15, 30, 60))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    yy, xx = np.mgrid[0:30, 0:60]
    blob = ((xx - 12) ** 2 + (yy - 15) ** 2) < 9 ** 2     # deep overlap region (edt up to ~9)
    dab = ((xx - 44) ** 2 + (yy - 15) ** 2) < 6 ** 2       # a separate brush-radius dab
    fp = blob | dab
    z = 7
    lab = SESSION_MANAGER.paint_sphere(state, z, 0, 3, 6, fp)   # radius-6 ball brush
    mv = state.current_mask_volume
    # the SEPARATE dab must have z-extent (a sphere), not just the centre slice
    assert int(mv[z, 15, 44]) == lab                      # painted on the click slice
    assert int(mv[z + 2, 15, 44]) == lab                  # ...and extruded in z (was 0 before the fix)
    assert int(mv[z - 2, 15, 44]) == lab


def test_3d_brush_thin_sliver_still_extrudes(tmp_path):
    """A section THINNER than the brush (a fast thin connector, or a sliver clipped
    at the canvas edge) must still extrude in z — it drew only a single plane when
    the core was a global-depth threshold instead of the EDT ridge."""
    vol = _write_volume(tmp_path, (15, 40, 60))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    fp = np.zeros((40, 60), bool)
    fp[19:21, 30:60] = True                                # 2px sliver running off the right edge
    z = 7
    lab = SESSION_MANAGER.paint_sphere(state, z, 0, 4, 6, fp)
    mv = state.current_mask_volume
    assert int(mv[z, 20, 55]) == lab
    assert int(mv[z + 1, 20, 55]) == lab                  # extrudes in z (was a single plane before)
    assert int(mv[z - 1, 20, 55]) == lab


def test_paint_merges_by_visible_colour(tmp_path):
    """A stroke of the selected colour MERGES into the adjacent same-colour cell
    (extends it, no new label, no recolour). An isolated stroke keeps that colour."""
    vol = _write_volume(tmp_path, (6, 30, 30))
    masks = np.zeros((6, 30, 30), np.uint8)
    masks[:, 4:10, 4:24] = 1
    masks[:, 12:18, 4:24] = 2
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), masks)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, vol)
    before = SESSION_MANAGER.ncolor_map(state)           # label → group
    g1 = before[1]                                        # cell 1's colour
    n_labels_before = len(set(int(x) for x in np.unique(state.current_mask_volume) if x))
    # paint cell-1's colour just below cell 1 (touching it) → should extend cell 1
    yy, xx = np.mgrid[0:30, 0:30]
    fp = (yy >= 10) & (yy < 12) & (xx >= 4) & (xx < 24)   # adjacent strip under cell 1
    target = SESSION_MANAGER.paint_sphere(state, 3, 0, g1, 0, fp)
    after = SESSION_MANAGER.ncolor_map(state)
    assert target == 1                                   # merged into cell 1, not a new label
    assert state.current_mask_volume[3, 11, 12] == 1     # the strip became cell 1
    assert after[1] == g1 and after[2] == before[2]      # colours unchanged (no recolour)
    n_labels_after = len(set(int(x) for x in np.unique(state.current_mask_volume) if x))
    assert n_labels_after == n_labels_before             # no new cell created
    # isolated stroke of an arbitrary colour → a new region that KEEPS that colour
    fp2 = ((xx - 15) ** 2 + (yy - 26) ** 2) < 3 ** 2
    iso = SESSION_MANAGER.paint_sphere(state, 3, 0, g1, 0, fp2)
    assert SESSION_MANAGER.ncolor_map(state)[iso] == g1  # stays the chosen colour


def _decode_raw(body, headers):
    W, H, D = (int(v) for v in headers["X-Shape"].split(","))
    n = W * H * D
    img = np.frombuffer(body, np.float16, n).reshape(D, H, W)
    md = headers["X-Mask-Dtype"]
    mask = None if md == "none" else np.frombuffer(body, np.dtype(md), n, offset=2 * n).reshape(D, H, W)
    assert len(body) == 2 * n + (0 if mask is None else n * mask.itemsize)
    return img, mask


def test_volume_raw_is_normalized_float16(tmp_path):
    """GET /api/volume_raw: intensity normalized to [0,1] as float16 (the exact
    bytes the 3D view uploads) from the FULL-precision data, not the 8-bit copy;
    X-Value-Range is the file's own range. No mask when none is loaded."""
    path = _write_volume(tmp_path, (6, 10, 12))
    src = tifffile.imread(str(path)).astype(np.float64)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    body, headers = SESSION_MANAGER.encode_volume_raw(state)
    assert headers["X-Shape"] == "12,10,6" and headers["X-Image"] == "float16"
    lo, hi = (float(v) for v in headers["X-Value-Range"].split(","))
    assert (lo, hi) == (src.min(), src.max())                      # 0..999, not the 8-bit 0..255
    img, mask = _decode_raw(body, headers)
    assert mask is None
    ref = (src - src.min()) / (src.max() - src.min())
    assert img.min() == 0 and img.max() == 1
    assert np.abs(img.astype(np.float64) - ref).max() <= 2 ** -11 + 1 / 65535   # float16 + 16-bit rounding
    assert len(np.unique(img)) > 256                               # more than 8 bits survive


def test_full_precision_slices_and_histogram(tmp_path):
    """The 16-bit endpoints carry the data at 16-bit precision: raw slices along
    every axis match the file (normalized) within one 16-bit step, and the
    whole-volume histogram has 65536 bins summing to the voxel count."""
    path = _write_volume(tmp_path, (6, 10, 12))
    src = tifffile.imread(str(path)).astype(np.float64)
    norm = (src - src.min()) / (src.max() - src.min())
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    for axis in (0, 1, 2):
        z = src.shape[axis] // 2
        body, headers = SESSION_MANAGER.encode_slice_raw(state, z, axis)
        W, H = (int(v) for v in headers["X-Shape"].split(","))
        sl = np.frombuffer(body, "<u2").reshape(H, W) / 65535.0
        np.testing.assert_allclose(sl, np.take(norm, z, axis=axis), atol=1 / 65535)
        assert headers["X-Value-Range"] == f"{float(src.min())!r},{float(src.max())!r}"
    body, headers = SESSION_MANAGER.encode_image_raw(state)             # the 2D view's Z slice
    W, H = (int(v) for v in headers["X-Shape"].split(","))
    np.testing.assert_allclose(np.frombuffer(body, "<u2").reshape(H, W) / 65535.0,
                               norm[state.volume_slice], atol=1 / 65535)
    counts = SESSION_MANAGER.volume_histogram(state)
    assert counts.size == 65536 and int(counts.sum()) == src.size
    assert int((counts > 0).sum()) > 256                             # finer than 8-bit bins


def test_full_precision_2d_image(tmp_path):
    """A single grayscale 2D image also keeps its full precision."""
    p = tmp_path / "img.tif"
    arr = (np.random.default_rng(1).random((20, 30)) * 5000).astype(np.uint16)
    tifffile.imwrite(str(p), arr)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    body, headers = SESSION_MANAGER.encode_image_raw(state)
    W, H = (int(v) for v in headers["X-Shape"].split(","))
    got = np.frombuffer(body, "<u2").reshape(H, W) / 65535.0
    ref = (arr - arr.min()) / (arr.max() - arr.min())
    np.testing.assert_allclose(got, ref, atol=1 / 65535)
    assert len(np.unique(got)) > 256


def test_volume_raw_carries_ncolor_groups(tmp_path):
    p = _write_volume(tmp_path, (6, 10, 12))
    m = np.zeros((6, 10, 12), np.uint16)
    m[1:4, 2:6, 2:6] = 300
    m[1:4, 2:6, 6:10] = 301
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), m)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    body, headers = SESSION_MANAGER.encode_volume_raw(state)
    _, mask = _decode_raw(body, headers)
    np.testing.assert_array_equal(mask, SESSION_MANAGER.ensure_ncolor(state))
    assert set(np.unique(mask)) - {0}, "labeled voxels carry a nonzero group"


def test_volume_raw_none_for_2d(tmp_path):
    p = tmp_path / "img.tif"
    tifffile.imwrite(str(p), (np.random.default_rng(0).random((40, 40)) * 255).astype(np.uint8))
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, p)
    assert SESSION_MANAGER.encode_volume_raw(state) is None


# ----- the two copies of the image: uint8 to segment, uint16 to show -----------


def _formulas(a):
    """Both copies and the range, worked out on the whole array at once."""
    f = a.astype(np.float32)
    f -= f.min()
    f /= f.max() or 1
    lo, hi = float(a.min()), float(a.max())
    u = (a.astype(np.float64) - lo) * (65535.0 / ((hi - lo) or 1))
    return (f * 255.0).astype(np.uint8), np.rint(u).astype(np.uint16), (lo, hi)


def _load(tmp_path, a):
    """The copies of *a* and its range, read from a file (no uint16 copy of an RGB image)."""
    tifffile.imwrite(str(tmp_path / "a.tif"), a, photometric="rgb" if a.shape[-1] == 3 else "minisblack")
    u8, is_rgb, is_volume, source = SESSION_MANAGER._load_image_from_path(tmp_path / "a.tif")
    assert (is_rgb, is_volume) == (a.shape[-1] == 3, a.ndim == 3 and a.shape[-1] != 3)
    return u8, *(source or (None, None))


@pytest.mark.parametrize("shape", [(7, 133, 141), (301, 507), (90, 80, 3)], ids=["stack", "2D", "RGB"])
@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "uint32", "float32", "float64"])
def test_images_are_normalized_as_a_whole(tmp_path, shape, dtype):
    a = np.random.default_rng(0).uniform(10, 240, shape)
    if dtype != "uint8":
        a = a * 100 - (12000 if dtype in ("int16", "float32", "float64") else 0)
    a = a.astype(dtype)
    u8, u16, ends = _load(tmp_path, a)
    expected = _formulas(a)
    assert u8.dtype == np.uint8 and np.array_equal(u8, expected[0])
    if shape[-1] != 3:
        assert u16.dtype == np.uint16 and np.array_equal(u16, expected[1]) and ends == expected[2]
    flat = np.full_like(a, 7)                          # nothing to stretch
    assert not _load(tmp_path, flat)[0].any()


@pytest.mark.parametrize("shape", [(8, 100, 120), (300, 320)], ids=["stack", "2D"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nan_and_infinity_leave_the_rest_visible(tmp_path, shape, dtype):
    a = np.random.default_rng(1).uniform(-3, 5, shape).astype(dtype)
    b, odd = a.copy(), [(0,) * a.ndim, (3,) * a.ndim, tuple(n - 1 for n in shape)]
    for at, value in zip(odd, (np.nan, np.inf, -np.inf)):
        a[at], b[at] = 0, value
    whole, holed = _load(tmp_path, a), _load(tmp_path, b)
    assert holed[2] == whole[2]
    for i, top in ((0, 255), (1, 65535)):
        assert [holed[i][at] for at in odd] == [0, top, 0]
        for at in odd:
            whole[i][at] = holed[i][at]
        assert np.array_equal(whole[i], holed[i])
    u8, u16, ends = _load(tmp_path, np.full(shape, np.nan, dtype))
    assert not u8.any() and not u16.any() and ends == (0, 0)


def test_opening_a_stack_takes_little_more_memory_than_its_copies(tmp_path):
    import tracemalloc

    a = np.random.default_rng(2).integers(0, 4000, (32, 512, 512)).astype(np.uint16)
    tifffile.imwrite(str(tmp_path / "a.tif"), a)
    tracemalloc.start()
    try:
        SESSION_MANAGER._load_image_from_path(tmp_path / "a.tif")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 3.5 * a.nbytes                       # the file, 1x and 0.5x for the copies


# ----- labels with a negative background ---------------------------------------


@pytest.mark.parametrize("dtype", ["int8", "int16", "int32", "float32"])
def test_negative_labels_are_background(tmp_path, dtype):
    shape = (6, 20, 20)
    mask = np.full(shape, -1, dtype)
    mask[1:3, 4:8, 4:8] = 3
    mask[0, 0, 0] = -100
    if dtype == "float32":
        mask[5] = np.nan
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), mask)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, _write_volume(tmp_path, shape))
    assert state.current_mask_volume.dtype == np.uint8
    assert np.array_equal(state.current_mask_volume, np.where(mask == 3, 3, 0))
    assert SESSION_MANAGER.ncolor_map(state)[:3] == [0, 0, 0] and len(SESSION_MANAGER.ncolor_map(state)) == 4


@pytest.mark.parametrize("top", [2**32 - 1, 2**40 + 7])
def test_enormous_labels_are_renumbered(tmp_path, top):
    """The colors are sent as a list as long as the highest label: billions of entries here."""
    shape = (6, 20, 20)
    mask = np.zeros(shape, np.uint32 if top < 2**32 else np.uint64)
    mask[1:3, 4:8, 4:8] = 7
    mask[1:3, 10:14, 4:8] = top
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), mask)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, _write_volume(tmp_path, shape))
    for value in (7, top):
        cell = state.current_mask_volume[mask == value]
        assert cell.min() == cell.max() and np.count_nonzero(state.current_mask_volume == cell[0]) == cell.size
    assert np.array_equal(state.current_mask_volume > 0, mask > 0)
    assert len(SESSION_MANAGER.ncolor_map(state)) == 3
    with pytest.raises(BadRequest, match="no free label"):
        SESSION_MANAGER.paint_sphere(state, 0, 0, 1, 0, np.ones(shape[1:], bool), label=2**32 - 1)
    assert np.array_equal(state.current_mask_volume > 0, mask > 0) and not SESSION_MANAGER.can_undo(state)


def test_negative_labels_are_background_in_2d(tmp_path):
    from ocdkit.viewer.routers.session_routes import api_sidecar_mask

    mask = np.full((40, 50), -1, np.int16)
    mask[4:9, 5:12] = 300
    tifffile.imwrite(str(tmp_path / "img.tif"), np.random.default_rng(3).integers(0, 255, mask.shape, np.uint8))
    tifffile.imwrite(str(tmp_path / "img_masks.tif"), mask)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, tmp_path / "img.tif")
    labels = np.frombuffer(base64.b64decode(api_sidecar_mask(state.session_id)["mask"]), np.uint32)
    assert np.array_equal(labels.reshape(mask.shape), np.where(mask == 300, 300, 0))


def test_axes_too_long_for_a_texture_keep_every_kth_voxel(tmp_path):
    """A graphics device holds only so many voxels per axis. An axis with more keeps every
    k-th one, the same ones in the intensity and the labels; a volume that fits is sent
    whole."""
    from ocdkit.viewer.routers.session_routes import api_ncolor_volume, api_volume_raw
    shape = (6, 32, 2304)
    path = _write_volume(tmp_path, shape)
    labels = np.random.default_rng(1).integers(0, 900, shape).astype(np.uint16)
    tifffile.imwrite(str(tmp_path / "vol_masks.tif"), labels)
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    whole, _ = _decode_raw(*SESSION_MANAGER.encode_volume_raw(state))
    assert whole.shape == shape
    for limit, sent, (kx, ky, kz) in ((2048, (6, 32, 1152), (2, 1, 1)),
                                      (4, (3, 4, 4), (576, 8, 2)),
                                      (2304, shape, (1, 1, 1)), (0, shape, (1, 1, 1))):
        reply = api_volume_raw(state.session_id, kind="instance", limit=limit)
        image, cells = _decode_raw(reply.body, reply.headers)
        assert image.shape == sent and reply.headers["X-Step"] == f"{kx},{ky},{kz}"
        np.testing.assert_array_equal(image, whole[::kz, ::ky, ::kx])
        np.testing.assert_array_equal(cells, labels[::kz, ::ky, ::kx])
        assert api_ncolor_volume(state.session_id, kind="instance", limit=limit).body == cells.tobytes()
