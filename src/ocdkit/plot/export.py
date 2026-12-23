"""Video and animation export utilities (ffmpeg-based)."""

import contextlib
import os
import subprocess
import tempfile

from .imports import *
from scipy import ndimage

from ..array import to_8_bit, to_16_bit


def _pixel_format(frames, formats):
    """The entry of ``formats``, a dict by number of channels, that fits ``frames``."""
    nchan = frames.shape[3] if frames.ndim == 4 else 1
    if frames.ndim not in (3, 4) or nchan not in formats:
        raise ValueError('frames must be (T, Y, X) or (T, Y, X, C) with 1, 3, or 4 channels, '
                         f'not {tuple(frames.shape)}')
    return formats[nchan]


def _run_ffmpeg(frames, pixel_format, fps, options, file):
    """Pipe ``frames`` to ffmpeg, which writes them to ``file``.

    ``options`` are the arguments between the input and the output file. Returns
    ``file``, or raises ``RuntimeError`` with ffmpeg's own message if it fails.
    """
    height, width = frames.shape[1:3]
    args = ['ffmpeg', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}', '-pix_fmt', pixel_format,
            '-r', str(fps), '-i', '-', *options, file]
    # The messages go to a file: a pipe that nobody reads could fill up and stop ffmpeg.
    with tempfile.TemporaryFile() as log:
        try:
            p = subprocess.Popen(args, stdin=subprocess.PIPE, stderr=log)
        except OSError as e:
            raise RuntimeError(f'ffmpeg could not be started ({e}). '
                               'Is it installed and on the PATH?') from e
        try:
            for frame in frames:
                p.stdin.write(frame.tobytes())
        except OSError:
            pass  # ffmpeg stopped early, and its message says why
        finally:
            with contextlib.suppress(OSError):
                p.stdin.close()
            failed = p.wait()
        if failed:
            log.seek(0)
            reason = log.read().decode(errors='replace').splitlines()[-5:]
            raise RuntimeError('\n'.join([f'ffmpeg could not write {file}:', *reason]))
    return file


def export_gif(frames, basename, basedir, scale=1, fps=15, loop=0, bounce=True):
    """Export frame sequence to GIF using ffmpeg with palette generation.

    Parameters
    ----------
    frames : ndarray
        Frames as ``(T, Y, X, C)`` or ``(T, Y, X)`` for grayscale.
    basename : str
        Base name for output file.
    basedir : str
        Directory to save into.
    scale : float
        Scale factor (applied via ``scipy.ndimage.zoom``; ffmpeg scaling is
        unreliable here).
    fps : int
        Frames per second.
    loop : int
        Number of loops (``0`` = infinite).
    bounce : bool
        If True, append reversed frames for ping-pong effect.

    Returns
    -------
    str
        Path of the written file.
    """
    pixel_format = _pixel_format(frames, {1: 'gray', 3: 'rgb24', 4: 'rgba'})
    if scale != 1:
        # grid_mode turns every pixel into a block of the same size.
        zoom = [1, scale, scale] + [1] * (frames.ndim - 3)
        frames = ndimage.zoom(frames, zoom, order=0, mode='nearest', grid_mode=True)
    frames = to_8_bit(frames)
    if bounce:
        frames = np.concatenate((frames, frames[::-1]), axis=0)
    return _run_ffmpeg(
        frames, pixel_format, fps,
        ['-an', '-filter_complex',
         '[0:v]palettegen=stats_mode=full[pal],[0:v][pal]paletteuse=dither=none',
         '-vcodec', 'gif', '-loop', str(loop)],
        os.path.join(basedir, basename + '_{}_fps_scale_{}.gif'.format(fps, scale)))


def export_movie(frames, basename, basedir, scale=1, fps=15):
    """Export frame sequence to MP4 video using ffmpeg.

    Parameters
    ----------
    frames : ndarray
        Frames as ``(T, Y, X, C)`` or ``(T, Y, X)`` for grayscale.
    basename : str
        Base name for output file.
    basedir : str
        Directory to save into.
    scale : float
        Output scale factor.
    fps : int
        Frames per second.

    Returns
    -------
    str
        Path of the written file.
    """
    pixel_format = _pixel_format(frames, {1: 'gray16le', 3: 'rgb48le', 4: 'rgba64le'})
    return _run_ffmpeg(
        to_16_bit(frames), pixel_format, fps,
        ['-f', 'lavfi', '-i', 'anullsrc',
         '-vf', 'scale=iw*{}:ih*{}:flags=neighbor'.format(scale, scale),
         '-shortest', '-c:v', 'mpeg4', '-q:v', '0'],
        os.path.join(basedir, basename + '_{}_fps.mp4'.format(fps)))
