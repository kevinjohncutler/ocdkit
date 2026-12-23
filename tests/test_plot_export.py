"""Tests for ocdkit.plot.export: GIF and MP4 files written by ffmpeg."""

import shutil
import subprocess

import numpy as np
import pytest

from ocdkit.plot import export as export_mod
from ocdkit.plot.export import export_gif, export_movie

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which('ffmpeg') and shutil.which('ffprobe')), reason='needs ffmpeg')

T, H, W = 5, 12, 20
CHANNELS = {'gray': (), 'one channel': (1,), 'RGB': (3,), 'RGBA': (4,)}


def _frames(channels=(), shape=(T, H, W)):
    """A bright column that moves right on black, with an opaque alpha channel."""
    frames = np.zeros((*shape, *channels), np.uint8)
    for t in range(len(frames)):
        frames[t, :, t] = 255
    if channels == (4,):
        frames[..., 3] = 255
    return frames


def _probe(file):
    """``(width, height, frames)`` of the video in ``file``."""
    out = subprocess.run(
        ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
         'stream=width,height,nb_read_frames', '-of', 'csv=p=0', file],
        capture_output=True, text=True, check=True, timeout=60).stdout
    return tuple(int(v) for v in out.strip().split(','))


def _first_frame(file, height, width):
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-i', file, '-frames:v', '1', '-f', 'rawvideo',
         '-pix_fmt', 'rgb24', '-'], capture_output=True, check=True, timeout=60).stdout
    return np.frombuffer(raw, np.uint8).reshape(height, width, 3)


def test_export_gif_and_movie_smoke(tmp_path, monkeypatch):
    calls = []

    class DummyStdin:
        def __init__(self):
            self.buf = bytearray()

        def write(self, data):
            self.buf.extend(data)

        def close(self):
            return None

    class DummyProc:
        def __init__(self, args, **_kwargs):
            calls.append(args)
            self.stdin = DummyStdin()

        def wait(self):
            return 0

    monkeypatch.setattr(export_mod.subprocess, "Popen", DummyProc)

    frames_rgb = (np.random.rand(2, 4, 4, 3) * 255).astype(np.uint8)
    frames_gray = (np.random.rand(2, 4, 4) * 255).astype(np.uint8)

    export_mod.export_gif(frames_rgb, "rgb", str(tmp_path), fps=5, scale=1, bounce=True)
    export_mod.export_gif(frames_gray, "gray", str(tmp_path), fps=5, scale=1, bounce=False)
    export_mod.export_movie(frames_rgb, "movie", str(tmp_path), fps=5)

    assert len(calls) >= 3


@needs_ffmpeg
@pytest.mark.parametrize('scale', [1, 2, 3])
@pytest.mark.parametrize('channels', CHANNELS.values(), ids=CHANNELS)
@pytest.mark.parametrize('export', [export_gif, export_movie])
def test_size_frames_and_picture(export, channels, scale, tmp_path, capfd):
    file = export(_frames(channels), 'out', str(tmp_path), scale=scale, fps=10)

    assert [str(p) for p in tmp_path.iterdir()] == [file]
    # A GIF runs forward and back unless told otherwise.
    count = 2 * T if export is export_gif else T
    assert _probe(file) == (W * scale, H * scale, count)
    # The bright column of the first frame is column 0, as wide as the scale.
    first = _first_frame(file, H * scale, W * scale).astype(int)
    expected = np.zeros_like(first)
    expected[:, :scale] = 255
    assert np.abs(first - expected).mean() < 1
    assert capfd.readouterr() == ('', '')


@needs_ffmpeg
def test_gif_without_bounce(tmp_path):
    assert _probe(export_gif(_frames(), 'out', str(tmp_path), bounce=False)) == (W, H, T)


@needs_ffmpeg
@pytest.mark.parametrize('export', [export_gif, export_movie])
def test_a_failed_export_raises_with_the_reason(export, tmp_path, capfd):
    # Enough data that ffmpeg stops while frames are still being written to it.
    frames = _frames(shape=(50, 200, 200))
    with pytest.raises(RuntimeError, match='No such file or directory'):
        export(frames, 'out', str(tmp_path / 'missing'))
    assert capfd.readouterr() == ('', '')


@pytest.mark.parametrize('export', [export_gif, export_movie])
def test_without_ffmpeg(export, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv('PATH', str(tmp_path))
    with pytest.raises(RuntimeError, match='ffmpeg could not be started'):
        export(_frames(), 'out', str(tmp_path))
    assert list(tmp_path.iterdir()) == []
    assert capfd.readouterr() == ('', '')


@pytest.mark.parametrize('export', [export_gif, export_movie])
@pytest.mark.parametrize('shape', [(H, W), (T, H, W, 2), (T, 1, H, W, 3)])
def test_frames_that_are_not_a_movie(export, shape, tmp_path):
    with pytest.raises(ValueError, match='frames must be'):
        export(np.zeros(shape, np.uint8), 'out', str(tmp_path), scale=2)
