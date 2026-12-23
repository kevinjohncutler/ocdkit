"""Ordinary NumPy arrays reach the tile viewer in a form that it can draw."""
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from ocdkit.tileserve import server  # noqa: E402

H, W = 6, 10
RAMP = np.arange(H * W).reshape(H, W)                    # 0 to 59
COLOR = np.stack([RAMP, RAMP[::-1], RAMP[:, ::-1]], -1) * 4
TYPES = ["?", "u1", "<u2", ">u2", "<i4", "i8", "<f2", "<f4", ">f4", "<f8", ">f8"]


@pytest.fixture(autouse=True)
def empty_store(monkeypatch):
    monkeypatch.setattr(server, "_SOURCES", {})
    monkeypatch.setattr(server, "_CONTENT_SIDS", {})


@pytest.fixture(scope="module")
def client():
    with TestClient(server.make_app()) as c:
        yield c


def tile(client, sid, label="a", query=""):
    """A full-size tile as the page decodes it, with its display settings."""
    reply = client.get(f"/tile/{sid}/{label}/99?fmt=raw{query}")
    assert reply.status_code == 200
    h = reply.headers
    shape = (int(h["x-level-height"]), int(h["x-level-width"]), int(h["x-channels"]))
    pixels = np.frombuffer(reply.content, np.dtype(h["x-dtype"]).newbyteorder("<")).reshape(shape)
    return pixels, h["x-mode"], float(h["x-lo"]), float(h["x-hi"])


def filled(array, meta=None, size=(W, H)):
    sid = server.register_pending(*size, ["a"])
    server.fill(sid, "a", array, meta)
    return sid


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("channels", [(), (1,)])
def test_single_channel_is_intensity_over_its_range(client, dtype, channels):
    array = RAMP.astype(dtype)
    sid = server.register(W, H, {"a": array.reshape(H, W, *channels)})
    pixels, mode, lo, hi = tile(client, sid)
    assert mode == "intensity" and pixels.dtype in (np.float16, np.float32) and pixels.shape == (H, W, 1)
    np.testing.assert_array_equal(pixels[..., 0], array.astype(np.float64))
    assert (lo, hi) == (array.min(), array.max())
    assert client.get(f"/info/{sid}").json()["meta"]["a"] == {"mode": "intensity", "lo": lo, "hi": hi}


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("channels", [3, 4])
def test_color_keeps_its_colors(client, dtype, channels):
    color = np.dstack([COLOR, np.full((H, W), 255)])[..., :channels]
    if dtype == "?":
        array, expected = color > 128, (color > 128) * 255
    elif np.dtype(dtype).kind == "f":                   # float color goes from 0 to 1
        array = expected = (color / 255).astype(dtype)
    else:
        array = expected = color.astype(dtype)
    pixels, mode, _, _ = tile(client, server.register(W, H, {"a": array}))
    assert mode == "rgb"
    if np.dtype(dtype).kind == "f":
        assert pixels.dtype == np.float32
        np.testing.assert_array_equal(pixels, expected.astype(np.float32))
    else:
        assert pixels.dtype == np.uint8 and pixels.shape == (H, W, 4)
        np.testing.assert_array_equal(pixels[..., :channels], expected)
        assert (pixels[..., 3] == 255).all()


def test_wide_integer_color_is_scaled_to_8_bit(client):
    array = np.dstack([COLOR * 16, np.full((H, W), 65535)]).astype(np.uint16)
    pixels, *_ = tile(client, server.register(W, H, {"a": array}))
    np.testing.assert_allclose(pixels[..., :3], COLOR * 255 / COLOR.max(), atol=0.5)
    assert (pixels[..., 3] == 255).all()


def test_gray_array_asked_for_as_color(client):
    pixels, mode, _, _ = tile(client, filled(RAMP.astype(np.uint8), {"mode": "rgb"}))
    assert mode == "rgb" and pixels.shape == (H, W, 4)
    np.testing.assert_array_equal(pixels[..., :3], np.repeat(RAMP[..., None], 3, -1))


@pytest.mark.parametrize("lo, hi, expected", [
    (np.float32(0.5), np.float64(20), (0.5, 20)), (np.int64(3), np.uint8(40), (3, 40)),
    (np.nan, np.nan, (0, 59)), (None, np.inf, (0, 59)), (10, None, (10, 59)), (80, np.nan, (80, 81)),
])
def test_limits_of_any_kind(client, lo, hi, expected):
    meta = {"mode": "intensity", "lo": lo, "hi": hi, "bit_max": np.uint16(4095)}
    sid = filled(RAMP.astype(np.float32), meta)
    info = client.get(f"/info/{sid}")
    assert info.status_code == 200
    assert info.json()["meta"]["a"] == {
        "mode": "intensity", "lo": expected[0], "hi": expected[1], "bit_max": 4095}
    assert tile(client, sid)[2:] == expected


@pytest.mark.parametrize("array, expected", [
    (np.full((H, W), 7.0), (7, 8)), (np.full((H, W), np.nan), (0, 1)), (np.ones((H, W), bool), (0, 1)),
    (np.where(RAMP < 3, np.nan, np.where(RAMP > 50, np.inf, RAMP)), (3, 50)),
])
def test_limits_of_unusual_data(client, array, expected):
    sid = server.register(W, H, {"a": array})
    assert client.get(f"/info/{sid}").status_code == 200
    assert tile(client, sid)[2:] == expected


@pytest.mark.parametrize("array", [
    RAMP * 1e4,                                         # above the largest float16
    (30000 + RAMP).astype(np.uint16),                   # float16 has steps of 16 here
    1e-7 * RAMP,
])
def test_values_that_float16_cannot_show(client, array):
    pixels, _, lo, hi = tile(client, server.register(W, H, {"a": array}))
    assert pixels.dtype == np.float32
    np.testing.assert_allclose((pixels[..., 0] - lo) / (hi - lo), RAMP / 59, atol=1e-4)


@pytest.mark.parametrize("array", [
    np.linspace(0, 65535, H * W).reshape(H, W).astype(np.uint16), RAMP / 59, RAMP - 30, 1000 + 10 * RAMP])
def test_other_values_take_half_the_transfer(client, array):
    pixels, _, lo, hi = tile(client, server.register(W, H, {"a": array}))
    assert pixels.dtype == np.float16
    np.testing.assert_allclose(pixels[..., 0].astype(float), array, atol=(hi - lo) / 500)


@pytest.mark.parametrize("dtype", ["<i4", ">u4", "<u8"])
def test_label_layer_keeps_exact_ids(client, dtype):
    labels = (RAMP + 2**24 + 1).astype(dtype)           # float32 would merge neighboring ids
    pixels, *_ = tile(client, filled(labels, {"downsample": "nearest"}))
    np.testing.assert_array_equal(pixels[..., 0], labels)


def test_float32_input_gives_the_same_bytes_as_before(client):
    rng = np.random.default_rng(0)
    gray = (rng.random((H, W)) * 9e4 - 1e4).astype(np.float32)
    gray[0, 0] = np.nan
    sid = filled(gray, {"mode": "intensity", "lo": 0.25, "hi": 7e4, "kind": "readout", "bit_max": 65535.0})
    reply = client.get(f"/tile/{sid}/a/99?fmt=raw")
    assert reply.content == np.clip(gray, -65504.0, 65504.0).astype("<f2").tobytes()
    assert client.get(f"/tile/{sid}/a/99?fmt=raw&f32=1").content == gray.tobytes()
    names = ("x-dtype", "x-mode", "x-lo", "x-hi", "x-kind", "x-bitmax", "x-channels", "x-downsample")
    assert [reply.headers[n] for n in names] == [
        "float16", "intensity", "0.25", "70000.0", "readout", "65535.0", "1", "mean"]
    color = rng.random((H, W, 3)).astype(np.float32)
    for meta in (None, {"mode": "rgb"}):
        sid = filled(color, meta)
        assert client.get(f"/tile/{sid}/a/99?fmt=raw").content == color.tobytes()
        assert client.get(f"/info/{sid}").json()["meta"]["a"] == {"mode": "rgb"}


def test_settings_of_a_color_layer_reach_the_page(client):
    # Code that takes the limits of any image gets NaN for some, which JSON cannot hold.
    sid = filled(np.zeros((H, W, 3)), {"lo": np.float64(0), "hi": np.nan, "scale": np.arange(3)})
    assert client.get(f"/info/{sid}").json()["meta"]["a"] == {"mode": "rgb", "lo": 0, "scale": [0, 1, 2]}
    assert tile(client, sid)[1:] == ("rgb", 0, 1)


def test_layer_of_another_program_is_kept_as_it_is(client):
    data = np.random.default_rng(0).integers(0, 256, (5, 7, 4), np.uint8)
    sid = filled(data, {"mode": "exc", "scale": np.float32(0.5), "total": np.int64(3), "name": "488"})
    assert client.get(f"/tile/{sid}/a/99?fmt=raw").content == data.tobytes()
    assert client.get(f"/info/{sid}").json()["meta"]["a"] == {
        "mode": "exc", "scale": 0.5, "total": 3, "name": "488"}


@pytest.mark.parametrize("shape, size", [
    ((H, W), (H, W)), ((H, W, 3), (H, W)), ((50, 100), (100, 100)), ((9, 9), (W, H))])
def test_wrong_size_is_an_error(shape, size):
    message = f"{shape[1]} x {shape[0]} pixels does not fit a source of {size[0]} x {size[1]}"
    with pytest.raises(ValueError, match=message):
        server.register(*size, {"a": np.zeros(shape, np.float32)})
    assert server._SOURCES == {}
    with pytest.raises(ValueError, match=message):
        filled(np.zeros(shape, np.float32), {"mode": "rgb" if len(shape) == 3 else "intensity"}, size)


def test_layer_may_be_sharper_than_its_source(client):
    # A host can declare a reduced size and fill the full resolution.
    sid = filled(np.zeros((2007, 3011), np.float32), size=(3011 // 3, 2007 // 3))
    assert tile(client, sid)[0].shape == (2007, 3011, 1)


@pytest.mark.parametrize("array, meta, message", [
    (np.zeros(5), None, "shape"), (np.zeros((H, W, 2)), None, "shape"),
    (np.zeros((2, H, W, 3)), None, "shape"), (np.zeros((H, W, 3)), {"mode": "intensity"}, "shape"),
    (np.zeros((H, W), complex), None, "complex128"), (np.full((H, W), "a"), None, "<U1"),
])
def test_array_that_is_no_image_is_an_error(array, meta, message):
    with pytest.raises(ValueError, match=message):
        filled(array, meta)
    with pytest.raises(ValueError, match=message):
        server.register_array(array, meta=meta)


def test_content_id_covers_everything_that_changes_the_tile(client):
    zeros, meta = np.zeros((40, 100), np.float32), {"mode": "intensity", "lo": 0.0, "hi": 5.0}
    variants = [
        dict(arr=zeros, meta=meta), dict(arr=zeros.T, meta=meta), dict(arr=zeros.view(np.int32), meta=meta),
        dict(arr=zeros, meta={**meta, "hi": 6.0}), dict(arr=zeros, meta=meta, label="other"), dict(arr=zeros),
        dict(arr=zeros, meta=meta, single_level=False, n_levels=3), dict(arr=zeros + 1, meta=meta),
    ]
    sids = [server.register_array(**v)[0] for v in variants]
    assert len(set(sids)) == len(variants)
    assert [server.register_array(**v)[0] for v in variants] == sids
    same = {"hi": np.float32(5), "lo": np.float64(0), "mode": "intensity"}
    assert server.register_array(zeros.copy(), meta=same)[0] == sids[0]
    assert tile(client, sids[1], "scalar")[0].shape == (100, 40, 1)
    assert tile(client, sids[3], "scalar")[3] == 6 and tile(client, sids[4], "other")[3] == 5


def test_changing_a_registered_array_does_not_change_its_tile(client):
    array = np.zeros((H, W), np.float32)
    first, label = server.register_array(array)
    array += 1
    assert tile(client, first, label)[0].max() == 0
    again, _ = server.register_array(np.zeros((H, W), np.float32))
    assert tile(client, again, label)[0].max() == 0
