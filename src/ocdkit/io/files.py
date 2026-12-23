"""File discovery and download utilities."""

import glob
import os
import re
import ssl
import sys
import uuid
from urllib.request import urlopen

from .imports import *
from natsort import natsorted
from tqdm import tqdm


def find_files(directory, suffix, exclude_suffixes=None):
    """Walk *directory* and return paths whose stems end with *suffix*.

    Parameters
    ----------
    directory : str or Path
        Root directory to search.
    suffix : str
        Stem suffix to match (e.g. ``"_mask"``).
    exclude_suffixes : list of str, optional
        Stem suffixes to exclude.

    Returns
    -------
    list of str
        Matching file paths.
    """
    if exclude_suffixes is None:
        exclude_suffixes = []
    matching = []
    for root, dirs, files in os.walk(directory):
        for basename in files:
            name, ext = os.path.splitext(basename)
            if name.endswith(suffix) and not any(name.endswith(ex) for ex in exclude_suffixes):
                matching.append(os.path.join(root, basename))
    return matching


def get_image_files(folder, mask_filter='_masks', img_filter='',
                    look_one_level_down=False,
                    extensions=('png', 'jpg', 'jpeg', 'tif', 'tiff'),
                    pattern=None):
    """Find image files in *folder*, excluding masks and other derivatives.

    Parameters
    ----------
    folder : str or Path
        Root directory to search.
    mask_filter : str
        Stem suffix used for mask files (default ``'_masks'``).
    img_filter : str
        Only include files whose stem ends with this string.
    look_one_level_down : bool
        Also search immediate subdirectories.
    extensions : sequence of str
        File extensions to include (without dot), in any letter case.
    pattern : str, optional
        Regex pattern the stem must match (anchored to end).

    Returns
    -------
    list of str
        Naturally sorted list of matching image file paths.

    Raises
    ------
    ValueError
        If no images are found.
    """
    mask_filters = ['_cp_masks', '_cp_output', '_flows', mask_filter]
    endings = tuple('.' + ext.lower() for ext in extensions)

    # Only the folder is escaped: it may be called "run [1]". The * skips hidden
    # files, such as the ._ copies that macOS writes on some network drives.
    folder = glob.escape(str(folder))
    listings = [os.path.join(folder, '*')]
    if look_one_level_down:
        listings.append(os.path.join(folder, '*', '*'))

    image_names = natsorted(im for listing in listings for im in glob.glob(listing)
                            if im.lower().endswith(endings))
    filtered = []
    for im in image_names:
        stem = os.path.splitext(im)[0]
        good = stem.endswith(img_filter) and not any(mf and stem.endswith(mf) for mf in mask_filters)
        if pattern is not None:
            good = good and bool(re.search(pattern + r'$', stem))
        if good:
            filtered.append(im)

    if not filtered:
        raise ValueError('no images found in folder')

    return filtered


def _https_context():
    """The context for ``urlopen``: ``None`` keeps Python's own certificate checks.

    Some installations, such as the macOS one from python.org, start without any
    certificates and refuse every server. The certificates of ``certifi`` stand
    in for the missing ones when it is installed. The checks are never turned off.
    """
    store = ssl.get_default_verify_paths()
    if sys.platform == "win32" or store.cafile or (store.capath and os.listdir(store.capath)):
        return None
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def download_url_to_file(url, dst, progress=True):
    """Download object at the given URL to a local path.

    The data goes to a temporary file that is renamed once it is complete, so a
    partial download never becomes *dst*: it raises and leaves *dst* as it was.
    The folder of *dst* is created when it is missing.
    """
    dst = os.path.abspath(os.path.expanduser(dst))
    # Not a ``tempfile``: only its owner could read the finished file.
    part = f"{dst}.{uuid.uuid4().hex[:8]}.part"
    try:
        with urlopen(url, context=_https_context()) as response:
            size = response.headers.get("Content-Length")
            size = int(size) if size else None
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(part, "xb") as f, tqdm(total=size, disable=not progress,
                                             unit="B", unit_scale=True, unit_divisor=1024) as pbar:
                while buffer := response.read(8192):
                    f.write(buffer)
                    pbar.update(len(buffer))
                received = f.tell()
        # A dropped connection ends the loop above just like the end of the file does.
        if size is not None and received != size:
            raise OSError(f"{url}: got {received} of {size} bytes")
        os.replace(part, dst)
    finally:
        if os.path.exists(part):
            os.remove(part)
