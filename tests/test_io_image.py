"""Tests for ocdkit.io.image: what is written comes back, in the format of the file name."""
import base64

import imagecodecs
import numpy as np
import pytest

from ocdkit.io import imread, imwrite
from ocdkit.io.image import encode_rgb_image


def _noise(dtype, shape):
    rng = np.random.default_rng(0)
    if np.dtype(dtype).kind == "f":
        return (rng.normal(size=shape) * 1000).astype(dtype)        # measurements, not limited to 0 to 1
    return rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype, endpoint=True)


def _labels():
    """256 square cells with a border of background, numbered from 1."""
    masks = np.zeros((256, 256), np.uint16)
    for i in range(256):
        y, x = 16 * (i // 16), 16 * (i % 16)
        masks[y + 2:y + 14, x + 2:x + 14] = i + 1
    return masks


GRAY, COLOR = (40, 50), (40, 50, 3)
LOSSLESS = [
    (ext, dtype, shape) for exts, dtype, shapes in [
        ("png jp2 jxl tif npy npz", "uint8", [GRAY]),
        ("png jp2 jxl tif npy npz", "uint16", [GRAY, COLOR]),
        ("jp2 jxl tif npy npz", "uint16", [(5, 40, 50)]),
        ("jxl tif npy npz", "float32", [GRAY, COLOR]),
        ("png jp2 webp bmp tif npy npz", "uint8", [COLOR, (40, 50, 4)]),
        ("bmp", "uint8", [GRAY]),
        ("tif npy npz", "int64", [GRAY]),
    ] for ext in exts.split() for shape in shapes
]


class TestRoundTrip:
    @pytest.mark.parametrize("ext, dtype, shape", LOSSLESS)
    def test_exact(self, tmp_path, ext, dtype, shape):
        arr = _noise(dtype, shape)
        if ext == "jxl" and dtype == "float32":
            arr = np.abs(arr)                       # both signs: see TestJpegXL.test_floats_of_both_signs
        path = str(tmp_path / f"a.{ext}")
        imwrite(path, arr)
        back = imread(path)
        assert back.dtype == arr.dtype
        np.testing.assert_array_equal(back, arr)

    @pytest.mark.parametrize("ext", ["png", "jp2", "jxl", "tif", "npy", "npz"])
    def test_big_endian(self, tmp_path, ext):
        """Some instruments write 16-bit files in the other byte order."""
        arr = _noise("uint16", GRAY)
        path = str(tmp_path / f"a.{ext}")
        imwrite(path, arr.astype(">u2"))
        np.testing.assert_array_equal(imread(path), arr)

    @pytest.mark.parametrize("ext", ["png", "jpg", "jp2", "jxl", "bmp", "tif", "npy", "npz", "other"])
    @pytest.mark.parametrize("view", [np.s_[..., 0], np.s_[:, ::-1, 0], np.s_[::2, 5:30, 1]])
    def test_view_of_a_color_image(self, tmp_path, ext, view):
        """One channel or a flipped picture is not contiguous in memory."""
        arr = _noise("uint8", COLOR)[view]
        path = str(tmp_path / f"a.{ext}")
        imwrite(path, arr)
        back = imread(path)
        assert back.shape == arr.shape
        if ext != "jpg":
            np.testing.assert_array_equal(back, arr)

    def test_flipped_color_webp(self, tmp_path):
        arr = _noise("uint8", COLOR)[:, ::-1]
        imwrite(str(tmp_path / "a.webp"), arr)
        np.testing.assert_array_equal(imread(str(tmp_path / "a.webp")), arr)

    @pytest.mark.parametrize("ext", ["PNG", "JXL", "TIF", "NPY", "NPZ"])
    def test_file_keeps_its_name(self, tmp_path, ext):
        imwrite(str(tmp_path / f"a.{ext}"), _labels())
        assert [f.name for f in tmp_path.iterdir()] == [f"a.{ext}"]
        np.testing.assert_array_equal(imread(str(tmp_path / f"a.{ext}")), _labels())


class TestJpegXL:
    def _write(self, tmp_path, arr, **options):
        path = tmp_path / "a.jxl"
        imwrite(str(path), arr, **options)
        return imread(str(path)), path.stat().st_size

    def test_labels_are_never_changed(self, tmp_path):
        np.testing.assert_array_equal(self._write(tmp_path, _labels())[0], _labels())
        np.testing.assert_array_equal(self._write(tmp_path, _labels().astype(np.uint8))[0], _labels().astype(np.uint8))

    @pytest.mark.parametrize("old_encoder", [True, False])
    def test_floats_of_both_signs(self, tmp_path, monkeypatch, old_encoder):
        """Exact, or an error that says what to do, but never changed values. libjxl refuses them from 0.12 on."""
        arr = _noise("float32", GRAY)
        arr[0, 0] = np.nan
        if not old_encoder:
            def refuse(*args, **options):
                raise imagecodecs.JpegxlError("JxlEncoderProcessOutput", None)
            monkeypatch.setattr(imagecodecs, "jpegxl_encode", refuse)
        try:
            back, _ = self._write(tmp_path, arr)
        except ValueError as exc:
            assert ".tif" in str(exc) and not list(tmp_path.iterdir())
        else:
            assert old_encoder
            np.testing.assert_array_equal(back, arr)

    @pytest.mark.parametrize("options", [dict(distance=1.0), dict(level=90), dict(quality=90), dict(lossless=False)])
    def test_lossy_on_request(self, tmp_path, options):
        arr = _noise("uint16", (64, 64))
        back, size = self._write(tmp_path, arr, **options)
        assert (back != arr).any()
        assert size < self._write(tmp_path, arr)[1]

    @pytest.mark.parametrize("channels", [3, 4])
    def test_color_picture_stays_small(self, tmp_path, channels):
        """An 8-bit color picture keeps distance=1.0 unless the caller chooses."""
        arr = _noise("uint8", (64, 64, channels))
        exact, exact_size = self._write(tmp_path, arr, lossless=True)
        np.testing.assert_array_equal(exact, arr)
        assert self._write(tmp_path, arr)[1] == self._write(tmp_path, arr, distance=1.0)[1] < 0.9 * exact_size


class TestJpeg2000:
    def test_signature_and_level(self, tmp_path):
        path = tmp_path / "a.jp2"
        arr = np.kron(np.arange(64, dtype=np.uint8).reshape(8, 8), np.ones((16, 16), np.uint8)) + _noise("uint8", (128, 128)) // 8
        imwrite(str(path), arr)
        exact = path.read_bytes()
        assert exact.startswith(b"\x00\x00\x00\x0cjP  \r\n\x87\n")
        imwrite(str(path), arr, level=30)
        assert path.stat().st_size < 0.5 * len(exact)
        assert np.abs(imread(str(path)).astype(int) - arr).max() < 64

    @pytest.mark.parametrize("dtype", ["uint32", "int32", "float32"])
    def test_refuses_what_it_would_change(self, tmp_path, dtype):
        """The encoder accepts 32-bit integers but does not return all of them unchanged."""
        with pytest.raises(ValueError):
            imwrite(str(tmp_path / "a.jp2"), _labels().astype(dtype))
        assert not (tmp_path / "a.jp2").exists()


class TestNpz:
    def test_only_array_of_any_name(self, tmp_path):
        np.savez(tmp_path / "a.npz", masks=_labels())
        np.testing.assert_array_equal(imread(str(tmp_path / "a.npz")), _labels())

    def test_first_unnamed_array_wins(self, tmp_path):
        np.savez(tmp_path / "a.npz", _labels(), flows=np.zeros(3))
        np.testing.assert_array_equal(imread(str(tmp_path / "a.npz")), _labels())

    def test_several_names_are_listed(self, tmp_path):
        np.savez(tmp_path / "a.npz", masks=_labels(), flows=np.zeros(3))
        with pytest.raises(ValueError, match="masks, flows"):
            imread(str(tmp_path / "a.npz"))


class TestImread:
    @pytest.mark.parametrize("ext", ["png", "jpg", "jp2", "webp", "jxl", "bmp", "tif", "npy", "npz", "xyz", ""])
    def test_missing_file_raises(self, tmp_path, ext):
        with pytest.raises(FileNotFoundError):
            imread(str(tmp_path / f"missing.{ext}"))

    def test_unreadable_content_gives_none(self, tmp_path):
        (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n\x1a\nxxxx")
        assert imread(str(tmp_path / "a.png")) is None


class TestEncodeRgbImage:
    @pytest.mark.parametrize("dtype, values, encoded", [
        ("uint8", [0, 1, 200, 255], [0, 1, 200, 255]),
        ("float16", [0, 0.5, 1.0, 2.0], [0, 128, 255, 255]),
        ("float32", [-0.5, 0.2, 1.0, 1.1], [0, 51, 255, 255]),
        ("float64", [np.nan, 0.999, np.inf, -np.inf], [0, 255, 255, 0]),
        ("bool", [False, True, True, False], [0, 255, 255, 0]),
        ("uint16", [0, 300, 32768, 65535], [0, 1, 128, 255]),
        ("int64", [-5, 0, 200, 300], [0, 0, 200, 255]),
    ])
    def test_values(self, dtype, values, encoded):
        img = np.repeat(np.array(values, dtype)[None, :, None], 3, axis=2)
        out = imagecodecs.png_decode(base64.b64decode(encode_rgb_image(img)))
        assert out.dtype == np.uint8
        assert out[0, :, 0].tolist() == encoded
