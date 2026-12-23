"""Pictures from memory and from disk, decoded for HDR drawing and hosted for a browser."""
import os
import urllib.request

import imagecodecs
import numpy as np
import opencodecs.uhdr as uhdr
import pytest

from ocdkit.io.figure_server import (
    ArraySource, BytesSource, PathSource, _peek_jxl_size, register, resolve_linear_p3)
from ocdkit.plot import image_grid
from ocdkit.tileserve import server


class Scene:
    """A picture that is not an array: known by the names of its attributes."""

    def __init__(self, **attributes):
        vars(self).update(attributes)


def _picture(height=96, width=128):
    """Linear light from 0 to 1, different in every channel."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return np.stack([x / (width - 1), y / (height - 1), (x + y) / (width + height - 2)], axis=-1)


def _jpeg(picture):
    return uhdr.encode_native(np.ascontiguousarray(picture), gamut="display-p3",
                              sdr_white_nits=1600.0, quality=95)


def _assert_shows(result, picture):
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, picture, atol=0.1)


class TestLinearLight:
    @pytest.mark.parametrize("name", ["a.jpg", "a.JPG", "a.Jpeg"])
    @pytest.mark.parametrize("downsample", [1, 2, 4, 8])
    def test_file_equals_memory(self, tmp_path, name, downsample):
        data, half = _jpeg(_picture()), downsample // 2
        (tmp_path / name).write_bytes(data)
        disk = resolve_linear_p3(Scene(rgb_path=tmp_path / name), downsample=downsample)
        memory = resolve_linear_p3(Scene(_rgb_uhdr=data), downsample=downsample)
        _assert_shows(disk, _picture()[half::downsample, half::downsample])
        np.testing.assert_array_equal(disk, memory)

    def test_a_copy_is_large_enough(self, tmp_path):
        (tmp_path / "a.jpg").write_bytes(_jpeg(_picture()))
        sizes = [max(resolve_linear_p3(Scene(rgb_path=tmp_path / "a.jpg"), target_px=target).shape)
                 for target in (10, 32, 33, 128, 500)]
        assert sizes == [16, 32, 64, 128, 128]

    @pytest.mark.parametrize("name", ["a.jpg", "a.jxl"])
    def test_saving_again_shows_the_new_picture(self, tmp_path, name):
        path, scene = tmp_path / name, Scene(rgb_path=tmp_path / name)
        for second, picture in enumerate([_picture(), _picture()[::-1]]):
            path.write_bytes(_jpeg(picture) if name.endswith("jpg") else ArraySource(picture, fmt="jxl").get_bytes())
            os.utime(path, (second, second))
            _assert_shows(resolve_linear_p3(scene), picture)
            assert resolve_linear_p3(scene) is resolve_linear_p3(scene)      # decoded once

    def test_new_bytes_in_memory_show_the_new_picture(self):
        scene = Scene()
        for picture in (_picture(), _picture()[::-1], _picture()[:, ::-1]):
            scene._rgb_uhdr = None                 # so that the address can be used again
            scene._rgb_uhdr = _jpeg(picture)
            _assert_shows(resolve_linear_p3(scene), picture)

    def test_a_small_copy_does_not_keep_the_full_picture(self):
        assert resolve_linear_p3(Scene(_rgb_uhdr=_jpeg(_picture())), downsample=8).base is None

    def test_pictures_without_hdr(self, tmp_path):
        flat = (_picture() * 255).astype(np.uint8)
        (tmp_path / "a.jpg").write_bytes(imagecodecs.jpeg_encode(flat, 95))
        (tmp_path / "a.jxl").write_bytes(imagecodecs.jpegxl_encode(flat, lossless=True))
        assert resolve_linear_p3(Scene(rgb_path=tmp_path / "a.jpg")) is None
        np.testing.assert_array_equal(resolve_linear_p3(Scene(rgb_path=tmp_path / "a.jxl")), flat.astype(np.float32) / 255)

    @pytest.mark.parametrize("name", ["a.jpg", "a.JPG", "a.JPEG"])
    def test_size_from_the_header(self, tmp_path, name):
        (tmp_path / name).write_bytes(_jpeg(_picture()))
        assert _peek_jxl_size(tmp_path / name) == (96, 128)

    @pytest.mark.parametrize("name", ["a.jpg", "a.JPG"])
    def test_grid_draws_arrays_and_saved_scenes_alike(self, tmp_path, name):
        (tmp_path / name).write_bytes(_jpeg(_picture()))
        svg = image_grid([_picture(), Scene(rgb_path=tmp_path / name)]).to_string()
        assert svg.count('data-hdr="1"') == 2


class TestRegister:
    """One URL per picture, so that showing it again neither stores nor sends it again."""

    def _hosted(self, url):
        return server.get_source(url.split("/")[-2]).attachments

    def test_same_picture_same_url(self, tmp_path):
        (tmp_path / "a.jpg").write_bytes(_jpeg(_picture()))
        first = register(PathSource(tmp_path / "a.jpg"))
        count = len(self._hosted(first))
        assert {register(PathSource(tmp_path / "a.jpg")) for _ in range(5)} == {first}
        assert register(BytesSource((tmp_path / "a.jpg").read_bytes())) == first
        assert len(self._hosted(first)) == count
        with urllib.request.urlopen(first, timeout=10) as answer:
            assert answer.read() == (tmp_path / "a.jpg").read_bytes()
            assert answer.headers["Content-Type"] == "image/jpeg"
            assert "immutable" in answer.headers["Cache-Control"]

    @pytest.mark.parametrize("fmt", ["uhdr", "jxl", "png"])
    def test_same_array_same_url(self, fmt):
        assert len({register(ArraySource(_picture(), fmt=fmt)) for _ in range(3)}) == 1

    def test_changed_picture_new_url(self, tmp_path):
        path, array = tmp_path / "a.png", _picture()
        path.write_bytes(b"one")
        stamp = path.stat()
        urls = [register(PathSource(path)), register(ArraySource(array, fmt="png"))]
        path.write_bytes(b"two")                               # even with the same size and time
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        array[:] = array[::-1].copy()                          # even in the same memory
        urls += [register(PathSource(path)), register(ArraySource(array, fmt="png"))]
        assert len(set(urls)) == 4
        assert self._hosted(urls[2])[urls[2].split("/")[-1]][0] == b"two"

    def test_same_bytes_as_another_type(self):
        png, jpeg = [register(BytesSource(b"bytes", media)) for media in ("image/png", "image/jpeg")]
        assert png != jpeg
        assert [self._hosted(url)[url.split("/")[-1]][2] for url in (png, jpeg)] == ["image/png", "image/jpeg"]
