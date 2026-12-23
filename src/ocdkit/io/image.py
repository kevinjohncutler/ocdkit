"""Image reading and writing (TIFF, NPY, NPZ, CZI, PNG, JPEG, JPEG 2000, WebP, JXL, BMP)."""

import logging
import os

from .imports import *
import tifffile
import imagecodecs

io_logger = logging.getLogger(__name__)


def _czi_file(path):
    """Open a Zeiss ``.czi`` file. The reader has no wheels for some new Python versions."""
    try:
        from aicspylibczi import CziFile
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Reading .czi files needs the aicspylibczi package. Install it with "
            "'pip install aicspylibczi'. On a Python version without a prebuilt package "
            "(3.14 and later for now), that needs CMake and a C++ compiler."
        ) from exc
    return CziFile(path)


def imread(filename):
    """Read an image from *filename*.

    Dispatches by extension:
    - ``.tif`` / ``.tiff`` -> tifffile
    - ``.npy`` -> numpy
    - ``.npz`` -> numpy (key ``arr_0``, else the only array in the file)
    - ``.czi`` -> aicspylibczi
    - everything else -> imagecodecs (``None`` if the content is not an image)

    A missing file raises :class:`FileNotFoundError` for every extension.
    """
    ext = os.path.splitext(filename)[-1].lower()
    if ext in ('.tif', '.tiff'):
        return tifffile.imread(filename)
    elif ext == '.npy':
        return np.load(filename)
    elif ext == '.npz':
        with np.load(filename) as archive:
            names = archive.files
            if 'arr_0' in names:
                return archive['arr_0']
            if len(names) == 1:
                return archive[names[0]]
        raise ValueError(f"{filename} holds {len(names)} arrays and none is called arr_0; "
                         f"pick one with np.load: {', '.join(names)}")
    elif ext == '.czi':
        # aicspylibczi is ~5x faster than bioio for raw pixel reads (146 MB
        # CZI: 19 ms vs 108 ms). bioio's value is its uniform multi-format
        # API and xarray output; for ndarray reads we can skip that overhead.
        return _czi_file(filename).read_image()[0]
    else:
        with open(filename, 'rb') as f:
            data = f.read()
        try:
            return imagecodecs.imread(data)
        except Exception as e:
            io_logger.critical('ERROR: could not read file, %s' % e)
            return None


def imwrite(filename, arr, **kwargs):
    """Save an image to *filename* using imagecodecs for encoding.

    Supported extensions:
    - ``.tif`` / ``.tiff`` -> tifffile
    - ``.npy`` / ``.npz`` -> numpy (``.npz`` is compressed)
    - ``.png`` -> imagecodecs (accepts ``level``)
    - ``.jpg`` / ``.jpeg`` -> imagecodecs (accepts ``level``)
    - ``.jp2`` -> imagecodecs (8 and 16 bit; lossless unless ``level``, a
      quality in decibels, is given)
    - ``.webp`` -> imagecodecs (accepts ``level`` or ``quality``)
    - ``.jxl`` -> imagecodecs (accepts ``effort``, and ``distance``, ``level``,
      or ``quality`` for a smaller, inexact file). Lossless by default, except
      that 8-bit RGB and RGBA pictures use ``distance=1.0``; pass
      ``lossless=True`` to keep those exact too.
    - ``.bmp`` -> imagecodecs (lossless)

    Other extensions fall back to PNG encoding.
    """
    ext = os.path.splitext(filename)[-1].lower()

    if ext in ('.tif', '.tiff'):
        tifffile.imwrite(filename, arr, **kwargs)
        return
    elif ext in ('.npy', '.npz'):
        # Given a name instead of a file, NumPy would turn "a.NPY" into "a.NPY.npy".
        with open(filename, 'wb') as f:
            (np.save if ext == '.npy' else np.savez_compressed)(f, arr, **kwargs)
        return

    # The encoders refuse views with gaps or reversed axes, such as rgb[..., 0], and
    # some read the bytes of a foreign order (big-endian files) as other numbers.
    arr = np.asarray(arr)
    arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder('='))

    if ext in ('.webp', '.jxl'):
        quality = kwargs.pop('quality', None)
        if quality is not None and kwargs.get('level') is None:
            kwargs['level'] = quality

    if ext == '.png':
        level = kwargs.pop('level', 9)
        encoded = imagecodecs.png_encode(arr, level=level, **kwargs)
    elif ext in ('.jpg', '.jpeg'):
        level = kwargs.pop('level', 95)
        encoded = imagecodecs.jpeg_encode(arr, level=level, **kwargs)
    elif ext == '.jp2':
        if arr.dtype.itemsize > 2:
            # imagecodecs takes 32-bit integers, but not all of them come back unchanged.
            raise ValueError(f"JPEG 2000 holds 8- and 16-bit images, not {arr.dtype}")
        encoded = imagecodecs.jpeg2k_encode(
            arr, **{'codecformat': 'jp2', 'reversible': True, **kwargs}
        )
    elif ext == '.webp':
        encoded = imagecodecs.webp_encode(arr, **kwargs)
    elif ext == '.jxl':
        effort = kwargs.pop('effort', 1)
        if all(kwargs.get(key) is None for key in ('lossless', 'distance', 'level')):
            # Labels and measurements have to come back unchanged. A color
            # picture is for looking at, and about ten times smaller this way.
            if arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[-1] in (3, 4):
                kwargs['distance'] = 1.0
            else:
                kwargs['lossless'] = True
        encoded = imagecodecs.jpegxl_encode(arr, effort=effort, **kwargs)
    elif ext == '.bmp':
        encoded = imagecodecs.bmp_encode(arr, **kwargs)
    else:
        encoded = imagecodecs.png_encode(arr, **kwargs)

    with open(filename, 'wb') as f:
        f.write(encoded)


def encode_rgb_image(img, format='png', effort_level=0,
                     quality_level=90, lossless=True):
    """Encode an RGB[A] array to a base-64 string for HTML embedding.

    Supports PNG, JPEG, WebP, and JPEG-XL via *imagecodecs*.
    Everything but uint8 is converted: float images are assumed [0, 1], bool
    and wider unsigned images use their full range, and signed images are
    assumed to hold 0 to 255. Values outside those ranges are clipped.
    """
    import base64

    if img.dtype != np.uint8:
        if img.dtype.kind == 'f':
            img = np.nan_to_num(img).clip(0, 1) * 255
        elif img.dtype.kind == 'i':
            img = img.clip(0, 255)
        else:
            img = img * (255 / (1 if img.dtype.kind == 'b' else np.iinfo(img.dtype).max))
        img = np.rint(img).astype(np.uint8)

    img = np.ascontiguousarray(img)

    fmt = format.lower()
    alias_map = {
        "jpeg": "jpg", "jpe": "jpg", "jfif": "jpg",
        "jpegxl": "jxl", "jxl": "jxl",
        "png": "png", "webp": "webp",
    }
    fmt = alias_map.get(fmt, fmt)

    if fmt == 'jpg':
        if img.ndim == 3 and img.shape[-1] == 4:
            raise ValueError("JPEG does not support alpha channel.")
        buf = imagecodecs.jpeg_encode(img, level=quality_level,
                                      lossless=(effort_level == 0))
    elif fmt == 'png':
        buf = imagecodecs.png_encode(img, level=effort_level)
    elif fmt == 'webp':
        buf = imagecodecs.webp_encode(img, level=quality_level,
                                      lossless=lossless)
    elif fmt == "jxl":
        buf = imagecodecs.jpegxl_encode(img, effort=effort_level,
                                        level=quality_level,
                                        lossless=lossless)
    else:
        raise ValueError(f"Unsupported format {fmt!r}; use 'png', 'jpg', 'webp', or 'jxl'.")

    return base64.b64encode(buf).decode("utf-8")
