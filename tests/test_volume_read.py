"""Reading, converting, and sending a volume quickly gives the same values as doing it plainly."""
import io

import numpy as np
import pytest
import tifffile
from imageio import v2 as imageio

pytest.importorskip("fastapi")

from ocdkit.viewer import sample_image  # noqa: E402
from ocdkit.viewer.routers.session_routes import api_mask_slice  # noqa: E402
from ocdkit.viewer.session import SESSION_MANAGER, _encode_png, _read_array  # noqa: E402


def _open(path):
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, path)
    return state


def test_empty_mask_slices_are_flagged(tmp_path):
    shape = (6, 32, 36)
    tifffile.imwrite(tmp_path / "v.tif", np.random.default_rng(0).integers(0, 4000, shape, dtype=np.uint16))
    labels = np.zeros(shape, np.uint8)
    labels[3, 4:9, 4:9] = 1
    tifffile.imwrite(tmp_path / "v_masks.tif", labels)
    state = _open(tmp_path / "v.tif")
    for kind in ("group", "instance"):
        full = api_mask_slice(state.session_id, z=3, kind=kind, skip_empty=True)
        assert full.headers["X-Mask-Empty"] == "0" and len(full.body) == 32 * 36
        assert api_mask_slice(state.session_id, z=5, kind=kind, skip_empty=True).body == b""
        empty = api_mask_slice(state.session_id, z=5, kind=kind)
        assert empty.headers["X-Mask-Empty"] == "1" and empty.body == bytes(32 * 36)


@pytest.mark.parametrize("options", [
    {}, {"compression": "zlib"}, {"compression": "lzw", "predictor": True}, {"compression": "zstd"}, {"imagej": True},
    {"bigtiff": True}, {"byteorder": ">"}, {"tile": (32, 32)}, {"ome": True}])
@pytest.mark.parametrize("dtype", ["u1", "u2", "f4"])
@pytest.mark.parametrize("shape", [(5, 40, 48), (40, 48), (40, 48, 3)])
def test_tiffs_read_as_imageio_does(tmp_path, options, dtype, shape):
    arr = np.random.default_rng(0).integers(0, 250, shape).astype(dtype)
    path = tmp_path / "v.tif"
    if shape[-1] == 3 and dtype != "u1" and options.get("imagej"):
        pytest.skip("ImageJ has no such files")
    if options.get("predictor") and dtype == "f4":
        options = {"compression": "lzw"}
    tifffile.imwrite(path, arr, photometric="rgb" if shape[-1] == 3 else "minisblack", **options)
    want, got = np.asarray(imageio.imread(path)), _read_array(path)
    assert got.shape == want.shape and np.array_equal(got, want)
    assert got.dtype == want.dtype.newbyteorder("=") and got.dtype.isnative


@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (2, 0, 4, 1, 3)])
def test_ome_tiffs_have_their_slices_in_the_order_of_the_metadata(tmp_path, order):
    """``order`` says which slice each page of the file is"""
    data = np.random.default_rng(0).integers(0, 4000, (5, 40, 48), dtype=np.uint16)
    pages = "".join(f'<TiffData IFD="{ifd}" FirstC="0" FirstT="0" FirstZ="{z}" PlaneCount="1"/>' for ifd, z in enumerate(order))
    ome = ('<?xml version="1.0"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">'
           '<Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="48" SizeY="40" SizeZ="5" SizeC="1" SizeT="1">'
           f'<Channel ID="Channel:0:0" SamplesPerPixel="1"/>{pages}</Pixels></Image></OME>')
    with tifffile.TiffWriter(tmp_path / "v.ome.tif", ome=False) as file:
        for z in order:
            file.write(data[z], photometric="minisblack", metadata=None, description=ome if z == order[0] else None)
    assert np.array_equal(tifffile.imread(tmp_path / "v.ome.tif"), data)
    assert np.array_equal(_read_array(tmp_path / "v.ome.tif"), data)


def test_tiffs_of_several_series_read_as_imageio_does(tmp_path):
    with tifffile.TiffWriter(tmp_path / "v.tif") as file:
        file.write(np.full((5, 40, 48), 7, np.uint16), photometric="minisblack")
        file.write(np.full((20, 24), 9, np.uint8), photometric="minisblack")
    want, got = np.asarray(imageio.imread(tmp_path / "v.tif")), _read_array(tmp_path / "v.tif")
    assert got.shape == want.shape and np.array_equal(got, want)


@pytest.mark.parametrize("shape", [(20, 30), (20, 30, 3), (20, 30, 4)])
def test_png_is_lossless(shape):
    a = np.random.default_rng(1).integers(0, 256, shape, dtype=np.uint8)
    assert np.array_equal(np.asarray(imageio.imread(io.BytesIO(_encode_png(a)))), a)


@pytest.mark.parametrize("dtype, lo, hi", [
    ("u2", 0, 65536), ("u2", 180, 4001), ("u1", 3, 200), ("i2", -3000, 2500), ("i1", -100, 90), ("u2", 7, 8), (">u2", 5, 900)])
@pytest.mark.parametrize("to", [np.uint8, np.uint16])
def test_the_table_of_levels_gives_the_direct_conversion(dtype, lo, hi, to):
    volume = np.random.default_rng(2).integers(lo, hi, (6, 150, 160)).astype(dtype)
    ends = sample_image.value_range(volume)
    direct = np.stack([sample_image.normalize(part, to, ends) for part in volume])   # too small for a table
    for known in (ends, None):
        got = sample_image.normalize(volume, to, known)
        assert got.dtype == to and np.array_equal(got, direct)
    assert np.array_equal(sample_image.normalize(volume[:, ::2, ::-1], to, ends), direct[:, ::2, ::-1])


def test_the_histogram_counts_every_voxel(tmp_path):
    tifffile.imwrite(tmp_path / "v.tif", np.random.default_rng(0).integers(0, 4000, (8, 32, 36), dtype=np.uint16))
    state = _open(tmp_path / "v.tif")
    hist = SESSION_MANAGER.volume_histogram(state)
    assert np.array_equal(hist, np.bincount(state.source_u16.ravel(), minlength=65536)) and hist.dtype == np.uint32


def test_the_histogram_of_many_small_slices_takes_little_memory(tmp_path):
    import tracemalloc

    vol = np.random.default_rng(0).integers(0, 65535, (2000, 16, 16)).astype(np.uint16)
    tifffile.imwrite(tmp_path / "many.tif", vol, photometric="minisblack")
    state = SESSION_MANAGER.get_or_create(None)
    SESSION_MANAGER.set_image(state, tmp_path / "many.tif")
    tracemalloc.start()
    hist = SESSION_MANAGER.volume_histogram(state)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert hist.sum() == vol.size
    assert peak < 50e6                                     # one set of counts is 0.5 MB
