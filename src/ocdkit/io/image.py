"""Image reading and writing (TIFF, NPY, NPZ, CZI, PNG, JPEG, JPEG 2000, WebP, JXL, BMP)."""

import importlib
import logging
import os

from .imports import *
import tifffile
import imagecodecs

from ..array.convert import native_byte_order

io_logger = logging.getLogger(__name__)


def _czi_reader():
    """The package that reads Zeiss ``.czi`` files: aicspylibczi, or czifile where that has
    no wheels for this Python or processor."""
    for name in ('aicspylibczi', 'czifile'):
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            reason = exc
    raise ImportError(
        "Reading .czi files needs the czifile package (Python 3.12 and later), which "
        "'pip install czifile' installs, or the aicspylibczi package. Without a prebuilt "
        "package for this computer, 'pip install aicspylibczi' needs CMake and a C++ compiler."
    ) from reason


def imread(filename):
    """Read an image from *filename*.

    Dispatches by extension:
    - ``.tif`` / ``.tiff`` -> tifffile
    - ``.npy`` -> numpy
    - ``.npz`` -> numpy (key ``arr_0``, else the only array in the file)
    - ``.czi`` -> aicspylibczi, or czifile where that is not installed
    - everything else -> imagecodecs (``None`` if the content is not an image)

    A missing file raises :class:`FileNotFoundError` for every extension.
    """
    ext = os.path.splitext(filename)[-1].lower()
    if ext in ('.tif', '.tiff'):
        return native_byte_order(tifffile.imread(filename))
    elif ext == '.npy':
        return native_byte_order(np.load(filename))
    elif ext == '.npz':
        with np.load(filename) as archive:
            names = archive.files
            if 'arr_0' in names or len(names) == 1:
                return native_byte_order(archive['arr_0' if 'arr_0' in names else names[0]])
        raise ValueError(f"{filename} holds {len(names)} arrays and none is called arr_0; "
                         f"pick one with np.load: {', '.join(names)}")
    elif ext == '.czi':
        # aicspylibczi is ~5x faster than bioio for raw pixel reads (146 MB
        # CZI: 19 ms vs 108 ms). bioio's value is its uniform multi-format
        # API and xarray output; for ndarray reads we can skip that overhead.
        reader = _czi_reader()
        if reader.__name__ == 'czifile':
            return _imread_czifile(reader, filename)
        return reader.CziFile(filename).read_image()[0]
    else:
        with open(filename, 'rb') as f:
            data = f.read()
        try:
            return imagecodecs.imread(data)
        except Exception as e:
            io_logger.critical('ERROR: could not read file, %s' % e)
            return None


def _imread_czifile(czifile, filename):
    """Read a .czi file with czifile, with the axes that aicspylibczi returns: scene, time, channel, depth, row, column."""
    scenes = []
    with czifile.CziFile(filename) as czi:
        for scene in czi.scenes.values():
            arr, dims = scene.asarray(), list(scene.dims)
            for d in 'TCZ':       # czifile leaves out axes of length one
                if d not in dims:
                    arr, dims = arr[None], [d] + dims
            order = [d for d in dims if d not in 'TCZYXS'] + list('TCZYX') + [d for d in dims if d == 'S']
            scenes.append(arr.transpose([dims.index(d) for d in order]))
    return np.stack(scenes)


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
      ``lossless=True`` to keep those exact too. Newer encoders refuse most
      32-bit float images that hold both negative and positive values.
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
        try:
            encoded = imagecodecs.jpegxl_encode(arr, effort=effort, **kwargs)
        except imagecodecs.JpegxlError as exc:
            if arr.dtype == np.float32 and (arr < 0).any() and (arr > 0).any():
                # libjxl 0.12 and later, at any effort for some images
                raise ValueError("This version of the JPEG XL encoder cannot store 32-bit floats of both signs "
                                 "exactly. Save the image as .tif or .npy instead.") from exc
            raise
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
