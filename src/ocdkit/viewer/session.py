"""Per-browser session state for the ocdkit viewer.

Tracks the current image, working directory, and file list of each browser. The
edits on 2D images are in :mod:`.state_store`.

Sessions are evicted via a combination of LRU cap and TTL, so a long-running
server cannot grow memory unboundedly as new browsers connect (issue #2).
"""

from __future__ import annotations

import base64
import errno
import functools
import gzip
import io
import json
import logging
import math
import os
import re
import secrets
import threading
import time
import weakref
import zlib
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

# Eviction limits — overridable via env vars in deployment.
import os as _os
SESSION_MAX_COUNT = int(_os.environ.get("OCDKIT_VIEWER_MAX_SESSIONS", "100"))
SESSION_TTL_SECONDS = float(_os.environ.get("OCDKIT_VIEWER_SESSION_TTL", "3600"))

import numpy as np
from imageio import v2 as imageio

from .exceptions import BadRequest, MaskFileChanged
from .masks import color_new_cells
from .sample_image import (
    _ensure_spatial_last,
    get_instance_color_table,
    get_preload_image_path,
    in_threads,
    load_image_uint8,
    normalize,
    value_range,
)
from .state_store import STATE_STORE, NewFile, make_private, replace_file, state_dir
from .uploads import is_upload, upload_folders, upload_id
from ._voxel_size import voxel_size

logger = logging.getLogger("ocdkit.viewer")

SUPPORTED_IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
}

SESSION_COOKIE_NAME = "OCDSESSION"

# files that belong to an image (<stem><suffix>.ext), longest first
_SIDECAR_SUFFIXES = ("_cp_masks_edited", "_masks_edited", "_cp_masks", "_masks", "_flows")

_TIFF_EXTS = (".tif", ".tiff")

# Lossless, and ImageJ reads it (it does not read zstd or LERC, for example)
_LABEL_TIFF = {"compression": "zlib", "photometric": "minisblack"}
# Errors that say that the folder of an image is read-only or gone
_NO_FOLDER = (errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOENT)


def _read_array(path: Path) -> np.ndarray:
    """An image, volume, or mask file as an array in the byte order of this computer.

    TIFFs go through opencodecs, which decodes them several times faster. It is used
    only when it returns the shape and type that tifffile reports for the only series,
    and not for OME-TIFFs, which can store their slices in any order. NumPy files go
    through NumPy, other layouts and formats through imageio."""
    arr = None
    if Path(path).suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
    if Path(path).suffix.lower() in _TIFF_EXTS:
        import tifffile
        try:
            import opencodecs
            with tifffile.TiffFile(path) as file:
                series = file.series
                plain = len(series) == 1 and not file.is_ome
                expected = (series[0].shape, series[0].dtype.newbyteorder("=")) if plain else None
            if expected:
                found = np.asarray(opencodecs.read(str(path)))
                if (found.shape, found.dtype.newbyteorder("=")) == expected:
                    arr = found
        except Exception as exc:                  # an unusual file, or a damaged one: imageio decides
            logger.debug("opencodecs could not read %s: %s", path, exc)
    if arr is None:
        arr = np.asarray(imageio.imread(path))
    return arr.astype(arr.dtype.newbyteorder("="), copy=False)


def _encode_png(array: np.ndarray) -> bytes:
    """*array* as a PNG (by opencodecs, or imageio for what that does not take)."""
    array = np.ascontiguousarray(array)
    try:
        import opencodecs
        return bytes(opencodecs.write(None, array, format="png", level=1))
    except Exception as exc:
        logger.debug("opencodecs could not write a PNG: %s", exc)
    buffer = io.BytesIO()
    imageio.imwrite(buffer, array, format="png", compress_level=1)
    return buffer.getvalue()


class _NotReplaced(FileExistsError):
    """The file with the name of a mask was left as it is. ``strerror`` completes the
    sentence that starts with its name."""

    def __init__(self, path: Path, reason: str) -> None:
        super().__init__(errno.EEXIST, reason, str(path))


class _OtherCells(_NotReplaced):
    """The file has been written since it was read here, or was never read here."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, "already exists and holds other cells, for example from another window")


class _Seen(NamedTuple):
    """A mask file as a session has read or written it last."""
    path: Path
    stamp: tuple
    checksum: int

    @staticmethod
    def stamp_of(path: Path) -> tuple:
        stat = os.stat(path)
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    @staticmethod
    def checksum_of(labels: np.ndarray) -> int:
        return zlib.crc32(np.ascontiguousarray(labels))

    def is_in(self, path: Path) -> bool:
        """Whether *path* still holds these labels. They decide if the stamp is another one:
        a network drive can change it when nobody has written the file."""
        return path == self.path and (self.stamp_of(path) == self.stamp
                                      or self.checksum_of(_read_array(path)) == self.checksum)

    @property
    def version(self) -> str:
        """What a page keeps of this, see ``SessionManager.mask_version``."""
        return ".".join(map(str, (*self.stamp, self.checksum)))


class _Unwritten(NamedTuple):
    """The labels of a closed volume that could not be written to their file *dest*, and
    what a session goes on with when the volume is opened again."""
    dest: Path
    labels: np.ndarray
    source: Optional[Path]
    seen: Optional[_Seen]


def _absolute(path) -> Path:
    """*path* made absolute. Symlinks are NOT followed: a linked file stays in the
    folder it was opened from, with the files that belong to it."""
    return Path(os.path.abspath(Path(path).expanduser()))


class _KeyedLocks:
    """One lock per key. A lock goes away once nobody holds it or waits for it."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: "weakref.WeakValueDictionary[Any, Any]" = weakref.WeakValueDictionary()

    def __call__(self, key):
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
            return lock


_WRITE_LOCKS = _KeyedLocks()                              # by file: one writer at a time


class _InOrder:
    """A lock that threads get in the order in which they ask for it, which those of
    ``threading`` do not promise: an undo must not overtake the stroke sent before it.
    The thread that has it can take it again."""

    def __init__(self) -> None:
        self._moved = threading.Condition()
        self._line: "deque[int]" = deque()                # the thread that has it, then those that wait
        self._depth = 0

    def __enter__(self) -> None:
        me = threading.get_ident()
        with self._moved:
            if not self._line or self._line[0] != me:
                self._line.append(me)
                self._moved.wait_for(lambda: self._line[0] == me)
            self._depth += 1

    def __exit__(self, *exc) -> None:
        with self._moved:
            self._depth -= 1
            if not self._depth:
                self._line.popleft()
                self._moved.notify_all()


def _session_store_path() -> Path:
    """On-disk record of each session's opened image path, so a server restart or dev
    ``--reload`` (which wipes the in-memory sessions) still restores the image a
    returning browser (same session cookie) had open, instead of reverting to the
    preload default. Just maps session_id -> path; the image is re-read on restore."""
    override = os.environ.get("OCDKIT_VIEWER_SESSION_STORE")
    return Path(override) if override else state_dir() / "sessions.json"


def _encode_array(arr: np.ndarray, *, level: int = 1) -> dict[str, Any]:
    """Pack an ndarray as ``{dtype, shape, gzip, b64}`` (C-order bytes).

    Matches omnipose ``_volume3d.encode_array`` / the JS ``decodeField`` so the
    3D viewer can consume a bundle built straight from session state.
    """
    arr = np.ascontiguousarray(arr)
    raw = gzip.compress(arr.tobytes(), level)
    return {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "gzip": True,
        "b64": base64.b64encode(raw).decode("ascii"),
    }


def _same_shape(a, b) -> bool:
    """Whether two shapes are the same but for axes of length 1: some programs leave
    them out of a file, and others add them."""
    return [n for n in a if n > 1] == [n for n in b if n > 1]


def _shape_in(path: Path) -> Optional[tuple]:
    """The shape of the image in the file *path*, from its header, or None if it holds none.
    Raises OSError if the file cannot be read, which says nothing about what it holds."""
    if not os.path.isfile(path):
        return None
    try:
        if path.suffix.lower() in _TIFF_EXTS:      # (imageio gives the shape of one page)
            import tifffile
            with tifffile.TiffFile(path) as file:
                return tuple(file.series[0].shape)
        from imageio import v3
        return tuple(v3.improps(path).shape)
    except Exception as exc:
        if getattr(exc, "errno", None):            # (not set if imageio does not know the format)
            raise
        return None


def _has_shape(path: Path, shape) -> bool:
    """Whether the file *path* holds an image of *shape*. Raises as ``_shape_in`` does."""
    found = _shape_in(path)
    return found is not None and _same_shape(found, shape)


def _has_twin(image: Path, shape) -> bool:
    """Whether another image of *shape* (its pixels, without colors) has the name of *image*
    but for the type: ``foo.tif`` and ``foo.png``. ``foo_masks.tif`` could be of either."""
    if not image.is_absolute():                    # the sample, which is no file
        return False
    for ext in sorted(SUPPORTED_IMAGE_EXTS):
        for path in (image.with_name(image.stem + ext), image.with_name(image.stem + ext.upper())):
            try:
                if not os.path.exists(path) or os.path.samefile(path, image):
                    continue
                found = _shape_in(path)
            except OSError:                        # there, but it cannot be read now
                return True
            if not found:
                continue
            pixels = [found]
            if found[-1] in (1, 2, 3, 4):
                pixels.append(found[:-1])
            if found[0] in (1, 3, 4):
                pixels.append(found[1:])
            if any(_same_shape(p, shape) for p in pixels):
                return True
    return False


def _narrow_labels(arr: np.ndarray) -> np.ndarray:
    """Downcast labels to the smallest uint that holds the highest one. Negative labels
    and NaN are background, which some programs write as -1."""
    arr = np.asarray(arr)
    if arr.dtype.kind in "if" and arr.size and not arr.min() >= 0:
        arr = np.where(arr > 0, arr, 0)
    return arr.astype(np.min_scalar_type(int(arr.max()) if arr.size else 0), copy=False)


_MAX_LABEL = 2**24            # the colors of cells are lists as long as the highest label


def _check_label(highest: int) -> None:
    """Refuse an edit that would make a label or a color group too high for those lists."""
    if highest > _MAX_LABEL:
        raise BadRequest("no free label", detail=f"Labels go up to {_MAX_LABEL}. Open the stack again: "
                                                 "that numbers its cells anew.")


def _file_labels(arr: np.ndarray) -> np.ndarray:
    """The labels of a mask file or a segmentation as the viewer keeps them. Labels too high
    for its lists of colors (such as a background of -1 that was stored without a sign) are
    renumbered, and also those that leave little room above them, where new cells get their
    labels."""
    arr = np.asarray(arr)
    if arr.size and arr.max() > _MAX_LABEL // 2:
        import fastremap
        arr = fastremap.renumber(np.where(arr > 0, arr, 0).astype(np.uint64))[0]
    return _narrow_labels(arr)


# What a request holds can be anything. These raise a ValueError that says what is wrong.

def _pixels(data: bytes, dtype: str, shape) -> np.ndarray:
    """The bytes of a request as an image of *shape*."""
    if not re.fullmatch("bool|u?int(8|16|32|64)|float(16|32|64)", dtype):
        raise ValueError(f"{dtype} is no type for the pixels of an image")
    if len(data) != np.dtype(dtype).itemsize * math.prod(shape):
        raise ValueError(f"{len(data)} bytes of {dtype} are no image of {shape[1]} x {shape[0]} pixels")
    return np.frombuffer(data, dtype).reshape(shape)


def _points(values, name: str) -> np.ndarray:
    """The *values* of a request as rows of x, y, and z."""
    with suppress(TypeError, ValueError, OverflowError):
        rows = np.asarray(values, dtype=np.float64).reshape(-1, 3)
        if len(rows) and np.isfinite(rows).all():
            return rows
    raise ValueError(f"{name} must hold numbers for x, y, and z")


def _holding(arr: np.ndarray, value: int) -> np.ndarray:
    """*arr*, or a wider copy of it when its dtype cannot hold *value*."""
    return arr if value <= np.iinfo(arr.dtype).max else arr.astype(np.min_scalar_type(value))


# A box is a tuple of one slice per axis, with plain start and stop: the part of a
# volume that an edit or a cell takes up, so that work on it does not depend on the
# size of the volume.

def _bounds(mask: np.ndarray) -> tuple:
    """The smallest box that contains all of *mask* (empty slices if nothing is set)."""
    box = []
    for axis in range(mask.ndim):
        hit = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))
        box.append(slice(int(hit[0]), int(hit[-1]) + 1) if hit.size else slice(0, 0))
    return tuple(box)


def _grown(box: tuple, by: int, shape) -> tuple:
    """*box* with *by* voxels more on every side, within *shape*."""
    return tuple(slice(max(s.start - by, 0), min(s.stop + by, n)) for s, n in zip(box, shape))


def _union(boxes) -> tuple:
    return tuple(slice(min(s.start for s in axis), max(s.stop for s in axis)) for axis in zip(*boxes))


def _within(box: tuple, outer: tuple) -> tuple:
    """*box* in the coordinates of the array cut out by *outer*."""
    return tuple(slice(s.start - o.start, s.stop - o.start) for s, o in zip(box, outer))


class _Values:
    """A flat array of labels in little memory: the distinct ``labels`` (sorted), their
    ``counts``, and in ``codes`` the index of each value among them (a single 0 when
    all values are the same). ``labels[codes]`` gives the values."""

    def __init__(self, values: np.ndarray) -> None:
        import fastremap
        self.labels, codes, self.counts = fastremap.unique(values, return_inverse=True, return_counts=True)
        n = len(self.labels)
        self.codes = np.zeros(1, np.uint8) if n == 1 else codes.astype(np.min_scalar_type(max(n - 1, 0)))

    def cells(self) -> list:
        """``(label, count)`` of every label but the background."""
        return [(label, n) for label, n in zip(self.labels.tolist(), self.counts.tolist()) if label]

    def boxes(self, where: np.ndarray, corner) -> dict:
        """The box of each label, for values that lie at the voxels *where* (a mask) of a
        volume cut out from *corner* on."""
        from scipy import ndimage
        codes = np.zeros(where.shape, np.min_scalar_type(len(self.labels)))
        codes[where] = self.codes.astype(codes.dtype) + 1
        return {label: tuple(slice(c + s.start, c + s.stop) for c, s in zip(corner, box))
                for label, box in zip(self.labels.tolist(), ndimage.find_objects(codes, len(self.labels) or 1))}


@dataclass
class _Edit:
    """One step of the undo history: the labels before and after the edit at the
    ``changed`` voxels (packed bits) of ``box``, and the color groups of the labels in it."""
    box: tuple
    changed: np.ndarray
    before: _Values
    after: _Values
    groups_before: dict
    groups_after: dict

    @property
    def nbytes(self) -> int:
        return self.changed.nbytes + self.before.codes.nbytes + self.after.codes.nbytes


def _locked(method):
    """Run a method of the manager with the lock of the session it is given."""
    @functools.wraps(method)
    def run(self, state, *args, **kwargs):
        with state.lock:
            return method(self, state, *args, **kwargs)
    return run


def _texture_step(shape, limit: int) -> tuple[int, ...]:
    """Per axis, the smallest k for which every k-th voxel is at most ``limit`` voxels
    (all of them for ``limit`` 0). The 3D view draws from textures, and a graphics
    device holds only so many voxels per axis of one."""
    return tuple(-(-n // limit) if limit > 0 else 1 for n in shape)


def _every(arr: np.ndarray, step) -> np.ndarray:
    return arr[tuple(slice(None, None, k) for k in step)]


@dataclass
class SessionState:
    session_id: str
    current_path: Optional[Path]
    directory: Optional[Path]
    files: list[Path] = field(default_factory=list)
    current_image: Optional[np.ndarray] = None
    image_is_rgb: bool = False
    current_volume: Optional[np.ndarray] = None  # (Z, Y, X) uint8 when a 3D stack is loaded
    # The display's full-precision copy: the grayscale image or volume normalized
    # to its own min..max as uint16 (0..65535), and that range in the source's
    # units. The uint8 copies above feed segmentation and the PNG fallbacks only;
    # the histogram, percentiles, 2D display and 3D volume use this.
    source_u16: Optional[np.ndarray] = None
    value_range: Optional[tuple] = None
    volume_slice: int = 0  # index of the slice currently shown in the 2D view
    current_mask_volume: Optional[np.ndarray] = None  # (Z, Y, X) label volume, if loaded
    current_ncolor_volume: Optional[np.ndarray] = None  # (Z, Y, X) ncolor group volume (cache)
    label_group: Optional[dict] = None  # stable label→group map (keeps colors fixed across edits)
    label_count: Optional[dict] = None  # voxels of each label, and a box that contains them: kept with
    label_box: Optional[dict] = None    # the groups by ensure_ncolor and every edit, never set alone
    undo_stack: Optional[list] = None  # diff-based mask edit history (server is the source of truth)
    redo_stack: Optional[list] = None
    # original mask file; edits autosave to its *_edited sibling (None: drawn here, no file yet)
    mask_source_path: Optional[Path] = None
    mask_seen: Optional[_Seen] = None  # the mask file as it was read or written last
    mask_unsaved: bool = False         # an edit is not in the file yet
    save_error: Optional[str] = None   # why the last save failed, until one succeeds ...
    save_error_path: Optional[Path] = None   # ... and the image that it was for
    mask_conflict: bool = False        # it failed because the file has cells of somebody else
    save_timer: Any = field(default=None, compare=False, repr=False)  # debounce timer for autosave
    # the mask files that this session made for 2D images, by path, as it wrote them: _Seen
    own_masks: dict = field(default_factory=dict)
    # Whoever changes the mask or needs all of it unchanged holds ``lock``. A save
    # holds it only while it copies the labels, and ``save_lock`` (always taken
    # first) until they are written, so an older copy never overwrites a newer one.
    lock: Any = field(default_factory=_InOrder, compare=False, repr=False)
    save_lock: Any = field(default_factory=threading.RLock, compare=False, repr=False)
    encoded_image: Optional[str] = None
    encoded_image_bytes: Optional[bytes] = None
    encoded_image_mime: str = "image/png"
    last_seen: float = 0.0  # unix time of most recent access (for TTL eviction)
    # the image that the browser had open, if it could not be opened again, as its ``name`` and
    # whether it was an ``upload``: those last only as long as the server runs
    lost_image: Optional[dict[str, Any]] = None

    def edits_key(self) -> str:
        """Where the edits on the current image are saved. An upload has no lasting path,
        so its content names them. The sample image has none at all: every session has
        its own edits on it."""
        path = self.current_path
        if path is None:
            return STATE_STORE.key(f"sample image of {self.session_id}")
        return STATE_STORE.key(f"upload {upload_id(path)}" if is_upload(path) else str(path.resolve()))


def display_config() -> dict[str, Any]:
    """The part of a page's config that is the same for every image."""
    return {
        "colorTable": get_instance_color_table().tolist(),
        "maskOpacity": 0.8,
        "maskThreshold": -2.0,
        "flowThreshold": 0.0,
        "cluster": True,
        "affinitySeg": True,
        "useWebglPipeline": True,
    }


class SessionManager:
    """Thread-safe LRU+TTL bounded store of per-browser sessions.

    The store has two eviction policies that run together:
      * LRU cap (``SESSION_MAX_COUNT``) — drops least-recently-used entries
        when the cap is exceeded.
      * TTL (``SESSION_TTL_SECONDS``) — drops entries idle for longer than TTL.
    """

    def __init__(
        self,
        *,
        max_count: int = SESSION_MAX_COUNT,
        ttl_seconds: float = SESSION_TTL_SECONDS,
    ) -> None:
        # OrderedDict preserves insertion order → cheap LRU bump via move_to_end
        self._sessions: "OrderedDict[str, SessionState]" = OrderedDict()
        self._lock = threading.Lock()
        self._store_lock = threading.Lock()
        self._opening = _KeyedLocks()        # by session id: its first image is read once
        # Edited masks that could not be written when their volume was closed. By file, they
        # count as its contents. If the file has cells of somebody else, they are for their
        # own session only, by ``_own_key``.
        self._unwritten: dict[Any, _Unwritten] = {}
        self._max_count = max_count
        self._ttl_seconds = ttl_seconds

    # -- eviction helpers --------------------------------------------------

    def _without_lock(self, work, *args):
        """Run slow *work* (it reads or writes a file) with the manager's lock
        released, so that other requests go on. Caller holds lock."""
        self._lock.release()
        try:
            return work(*args)
        finally:
            self._lock.acquire()

    def _evict_unlocked(self) -> None:
        """Drop expired (TTL) and excess (LRU) sessions. Caller holds lock."""
        before = list(self._sessions.values())
        if self._ttl_seconds > 0:
            now = time.time()
            stale = [sid for sid, st in self._sessions.items()
                     if now - st.last_seen > self._ttl_seconds]
            for sid in stale:
                self._sessions.pop(sid, None)
        while len(self._sessions) > self._max_count:
            self._sessions.popitem(last=False)
        for state in [st for st in before if st.session_id not in self._sessions]:
            self._without_lock(self._leave_mask, state)

    def _touch_unlocked(self, state: SessionState) -> None:
        state.last_seen = time.time()
        self._sessions.move_to_end(state.session_id, last=True)

    # -- inspection (used by tests) ----------------------------------------

    def session_count(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _apply_image(self, state: SessionState, image: np.ndarray,
                     is_rgb: bool, is_volume: bool, source: Optional[tuple] = None) -> None:
        """Store a loaded image/volume on the session + (re)encode the 2D view.

        For a volume the full ``(Z, Y, X)`` stack is kept and the middle slice
        feeds the 2D pipeline. Shared by the create and set-image paths so a
        preloaded volume behaves the same as one opened later.
        """
        state.source_u16, state.value_range = (source if source is not None else (None, None))
        if is_volume:
            state.current_volume = np.ascontiguousarray(image, dtype=np.uint8)
            state.volume_slice = int(state.current_volume.shape[0] // 2)
            state.current_image = np.ascontiguousarray(
                state.current_volume[state.volume_slice], dtype=np.uint8
            )
            state.image_is_rgb = False
        else:
            state.current_volume = None
            state.volume_slice = 0
            state.current_image = np.ascontiguousarray(image, dtype=np.uint8)
            state.image_is_rgb = is_rgb
        raw_bytes = self._encode_image_bytes(state.current_image, is_rgb=state.image_is_rgb)
        state.encoded_image_bytes = raw_bytes
        state.encoded_image_mime = "image/png"
        state.encoded_image = (
            "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")
        )

    def _create_session_unlocked(self, session_id: Optional[str]) -> SessionState:
        # A browser whose session is gone (the server was restarted) keeps its id: the
        # pages that are open go on with it, and so does the cookie that a reload sends.
        if not re.fullmatch(r"[\w-]{22}", session_id or "", re.ASCII):
            session_id = secrets.token_urlsafe(16)
        initial_path = get_preload_image_path()
        if initial_path and initial_path.exists():
            initial_path = _absolute(initial_path)
            image, is_rgb, is_volume, source = self._load_image_from_path(initial_path)
            directory = initial_path.parent
            files = self._images_around(initial_path)
        else:
            image = load_image_uint8(as_rgb=True)
            is_rgb = image.ndim == 3 and image.shape[-1] >= 3
            is_volume = False
            source = None
            directory = None
            files = []
            initial_path = None
        last = self._store_entry(session_id)
        state = SessionState(
            session_id=session_id,
            current_path=initial_path,
            directory=directory,
            files=files,
            encoded_image=None,
            lost_image=({"name": Path(last["path"]).name, "upload": bool(last.get("upload"))}
                        if last.get("path") else None),
        )
        self._apply_image(state, image, is_rgb, is_volume, source)
        self._maybe_auto_mask(state)
        state.last_seen = time.time()
        return state

    def get_or_create(self, session_id: Optional[str]) -> SessionState:
        # Every request needs the manager's lock, so it is released while the image of a
        # new session is read. Only requests with the same cookie wait for that.
        with self._opening(session_id or object()), self._lock:
            state = self._sessions.get(session_id)
            # Not in memory: try the on-disk store (survives a restart / --reload)
            # so a returning browser keeps its opened image instead of reverting.
            if state is None and session_id:
                state = self._without_lock(self._restore_from_store_unlocked, session_id)
            if state is None:
                state = self._without_lock(self._create_session_unlocked, session_id)
            self._sessions[state.session_id] = state
            # Evict last: a browser that returns after a long time keeps its own session.
            self._touch_unlocked(state)
            self._evict_unlocked()
            return state

    # -- on-disk opened-image store (restart/reload survival) ---------------

    def _store_load(self) -> dict:
        try:
            data = json.loads(_session_store_path().read_text(encoding="utf-8"))
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}

    def _store_entry(self, session_id: str) -> dict:
        """What is stored of a session: the ``path`` of the image that it showed last, among others."""
        entry = self._store_load().get(session_id)
        return entry if isinstance(entry, dict) else {}

    @staticmethod
    def _store_uploads(entry: Any) -> dict:
        uploads = entry.get("uploads") if isinstance(entry, dict) else None
        return uploads if isinstance(uploads, dict) else {}

    def _store_save(self, state: SessionState) -> None:
        path = state.current_path
        with self._store_lock:
            data = self._store_load()
            uploads = self._store_uploads(data.pop(state.session_id, None))
            entry = {"path": str(path)} if path is not None else {}
            if path is not None and is_upload(path):
                entry["upload"] = True
                if state.current_volume is None:
                    uploads.pop(str(path), None)  # (the last one opened is the last in the list)
                    uploads[str(path)] = state.current_image.shape[:2]
            if uploads:
                entry["uploads"] = dict(list(uploads.items())[-50:])
            if entry:
                data[state.session_id] = entry
            data = dict(list(data.items())[-200:])    # keep the store bounded
            try:
                with NewFile(_session_store_path()) as new:
                    new.write(json.dumps(data).encode("utf-8"))
                    new.put_in_place()
            except OSError:
                pass

    def upload_shape(self, session_id: str, path: str) -> Optional[tuple[int, int]]:
        """The height and width of the 2D image *path* if a browser sent it in this session.
        A page can show such an image longer than the server has its file."""
        shape = self._store_uploads(self._store_entry(session_id)).get(path)
        return shape and tuple(shape)

    def _restore_from_store_unlocked(self, session_id: str) -> Optional[SessionState]:
        path = self._store_entry(session_id).get("path")
        if not path or not (path := Path(path)).exists():
            return None
        try:
            image, is_rgb, is_volume, source = self._load_image_from_path(path)
        except Exception:
            return None
        state = SessionState(
            session_id=session_id,                    # REUSE the id — the cookie matches
            current_path=path,
            directory=path.parent,
            files=self._images_around(path),
            encoded_image=None,
        )
        self._apply_image(state, image, is_rgb, is_volume, source)
        self._maybe_auto_mask(state)
        state.last_seen = time.time()
        return state

    def get(self, session_id: str) -> SessionState:
        with self._lock:
            state = self._sessions[session_id]
            self._touch_unlocked(state)
            return state

    def _load_image_from_path(self, path: Path) -> tuple[np.ndarray, bool, bool, Optional[tuple]]:
        """Read an image or volume. Returns ``(array, is_rgb, is_volume, source)``:
        ``array`` is uint8 (for segmentation and the PNG fallbacks) and ``source``
        is ``(uint16 normalized to min..max, (min, max))`` for a grayscale image or
        volume, the full-precision copy the display uses (None for RGB).

        A 3-D array is treated as a ``(Z, Y, X)`` volume only when neither the
        first nor the last axis is a small channel count — so ``(Y, X, 3)`` RGB
        and ``(3, Y, X)`` channels-first stay 2-D images. A single channel is no
        axis at all: ``(Y, X, 1)`` is a grayscale image and ``(Z, Y, X, 1)`` a volume.
        """
        arr = _read_array(path)
        while arr.ndim > 2 and 1 in (arr.shape[0], arr.shape[-1]):
            arr = arr[0] if arr.shape[0] == 1 else arr[..., 0]
        ends = value_range(arr)          # of the whole stack
        if arr.ndim == 3 and arr.shape[0] not in (3, 4) and arr.shape[-1] not in (2, 3, 4):
            return normalize(arr, np.uint8, ends), False, True, (normalize(arr, np.uint16, ends), ends)
        arr = _ensure_spatial_last(arr)
        source = (normalize(arr, np.uint16, ends), ends) if arr.ndim == 2 else None
        arr = normalize(arr, np.uint8, ends)
        is_rgb = arr.ndim == 3 and arr.shape[-1] >= 3
        return arr, is_rgb, False, (None if is_rgb else source)

    def set_mask(self, state: SessionState, path: Path,
                 source_path: Optional[Path] = None) -> None:
        """Load a label volume from *path* and attach it to the session.

        Masks are kept as integer labels (not normalized); their spatial shape
        must match the loaded volume. Feeds the 3D bundle's label layer.

        ``source_path`` is the ORIGINAL mask file edits are derived from (used to
        compute the ``*_edited`` autosave target); defaults to *path*. When
        resuming from an already-edited file we load *path* (the edited one) but
        keep ``source_path`` pointing at the original so we keep one edited file.
        """
        path, source = _absolute(path), _absolute(source_path or path)
        with self._replacing(state):
            if self._take_back(state, path):
                return
            if not path.exists():
                raise FileNotFoundError(path)
            if state.current_volume is None:
                raise ValueError("masks require a loaded volume")
            stamp = _Seen.stamp_of(path)      # before it is read, so that any later change counts
            arr = _read_array(path)
            if not _same_shape(arr.shape, state.current_volume.shape):
                raise ValueError(
                    f"mask shape {tuple(arr.shape)} does not match "
                    f"volume shape {tuple(state.current_volume.shape)}"
                )
            self._attach_mask(state, _file_labels(arr.reshape(state.current_volume.shape)), source,
                              _Seen(path, stamp, _Seen.checksum_of(arr)))

    @staticmethod
    def _attach_mask(state: SessionState, labels: Optional[np.ndarray], source: Optional[Path],
                     seen: Optional[_Seen]) -> None:
        state.current_mask_volume = labels
        state.current_ncolor_volume = None
        state.label_group = None   # fresh mask → fresh stable color map
        state.undo_stack = None
        state.redo_stack = None
        state.mask_source_path = source
        state.mask_seen = seen

    def _own_key(self, state: SessionState) -> tuple[str, Optional[Path]]:
        """The key in ``_unwritten`` of labels that only their own session gets back. An
        upload is found by it when the same file is sent again."""
        path = state.current_path
        return state.session_id, path and self._lasting(state, path)

    def _take_back(self, state: SessionState, key) -> bool:
        """Go on with the labels that could not be written, if *key* has some for this volume."""
        kept, volume = self._unwritten.get(key), state.current_volume
        if kept is None or volume is None or kept.labels.shape != volume.shape:
            return False
        del self._unwritten[key]
        self._attach_mask(state, kept.labels, kept.source, kept.seen)
        self.schedule_autosave(state)      # try again
        return True

    # The masks of an image are beside it, under its stem: ``foo.tif`` has ``foo_masks.tif``.
    # A stack and its projection (``foo.tif`` and ``foo.png``) share that name, so only a file
    # with the shape of the image counts as its mask. An image that finds the name of its
    # edited mask taken by such a file uses its full name instead: ``foo.png_masks_edited.tif``.
    # So do two images of one shape (see ``_has_twin``). Each shows ``foo_masks.tif`` until it has
    # a file of its own, which therefore comes first, and neither writes it.

    def _fits(self, path: Path, shape) -> bool:
        """Whether *path* holds labels of *shape* (also when they could not be written yet).
        A file that cannot be read now (a share does not answer) may hold them, so no
        older file is shown in its place, and no other one written."""
        unwritten = self._unwritten.get(path)
        if unwritten is not None:
            return unwritten.labels.shape == shape
        try:
            return _has_shape(path, shape)
        except OSError:
            return True

    def _edited_mask_path(self, source: Path) -> Path:
        """``foo_masks.tif`` → ``foo_masks_edited.tif`` (never overwrites the
        original). An already-``_edited`` source maps to itself, so resuming +
        re-saving keeps a single edited file (no ``_edited_edited``). It is a
        TIFF even if the source is not: a JPEG would change the labels."""
        source = Path(source)
        suffix = source.suffix if source.suffix.lower() in _TIFF_EXTS else ".tif"
        return source.with_name(source.stem.removesuffix("_edited") + "_edited" + suffix)

    def _edited_mask_paths(self, source: Path, image: Optional[Path]) -> tuple[Path, Path]:
        """Where the edits of the mask file *source* of *image* (None: the sample) go: the
        first name, or the second one if a mask of another shape has the first."""
        edited, image = self._edited_mask_path(source), image or source
        rest = edited.stem.removeprefix(image.name).removeprefix(image.stem).lstrip("_")
        return edited, edited.with_name(f"{image.name}_{rest}{edited.suffix}")

    def _newest_mask_path(self, source: Path, image: Optional[Path], shape) -> Path:
        """The ``*_edited`` sibling of the mask file *source* if there is one, else *source*."""
        first, second = self._edited_mask_paths(source, image)
        for path in (second, first, first.with_suffix(source.suffix)):   # other programs write a PNG
            if self._fits(path, shape):
                return path
        return source

    def _free_mask_path(self, source: Path, image: Optional[Path], shape) -> Path:
        """The file that the edits of the mask file *source* are written to."""
        first, second = self._edited_mask_paths(source, image)
        if self._fits(second, shape) or (image is not None and _has_twin(image, shape)):
            return second
        taken = first in self._unwritten or os.path.exists(first)
        return second if taken and not self._fits(first, shape) else first

    @staticmethod
    def _drawn_mask_path(image: Path, shape) -> Path:
        """The name of a mask for an image that has none, one ``_auto_mask_path`` finds."""
        return image.with_name((image.name if _has_twin(image, shape) else image.stem) + "_masks.tif")

    def _mask_destination(self, state: SessionState) -> Optional[Path]:
        """The file the session's mask is saved to (see also ``_lasting``). None when there
        is nothing to save."""
        mask, source, image = state.current_mask_volume, state.mask_source_path, state.current_path
        if mask is None or (source is None and (image is None or not mask.any())):
            return None
        return self._free_mask_path(source or self._drawn_mask_path(image, mask.shape), image, mask.shape)

    @staticmethod
    def _lasting(state: SessionState, path: Path) -> Path:
        """Where the mask file *path* really is. The folder of an upload goes away with the
        server, so the labels made on it are where the edits on uploaded 2D images are."""
        return STATE_STORE.labels_path(state.edits_key()) if is_upload(path) else path

    @staticmethod
    def _mask_names(image: Path) -> list[Path]:
        """Every name of a mask of *image*, of the image's own type or a TIFF."""
        # Prefer the BASE mask (so it stays the source + _maybe_auto_mask resumes
        # from its *_edited sibling); fall back to a standalone *_edited only when
        # no base exists. Beside ``foo.TIF``, ``foo_masks.tif`` comes first: on many drives
        # both spellings are one file, and that is the one of ``_drawn_mask_path``.
        exts = (".tif", image.suffix) if image.suffix.lower() == ".tif" else (image.suffix, ".tif")
        return [image.with_name(name + suffix + ext)
                for name in (image.name, image.stem)
                for suffix in ("_masks", "_cp_masks", "_masks_edited", "_cp_masks_edited")
                for ext in exts]

    def _auto_mask_path(self, image: Optional[Path], shape) -> Optional[Path]:
        """The mask file of an *image* of *shape*: env override, else a sibling named
        ``<stem>_masks`` / ``_cp_masks`` / ``_masks_edited``."""
        env = _os.environ.get("OCDKIT_VIEWER_SAMPLE_MASKS")
        paths = [_absolute(env)] if env else []
        if image is not None:
            paths += self._mask_names(image)
        return next((path for path in paths if self._fits(path, shape)), None)

    def try_auto_mask(self, state: SessionState) -> Optional[str]:
        """Attach an auto-detected sibling mask now (load-masks button). Prefers the
        ``*_edited`` variant. Returns the loaded path, or None if none found / failed."""
        if state.current_volume is None or state.current_path is None:
            return None
        with self._replacing(state):
            image, shape = state.current_path, state.current_volume.shape
            if self._take_back(state, self._own_key(state)):
                return str(self._mask_destination(state))
            source = self._auto_mask_path(image, shape)
            load = self._lasting(state, image)
            if load == image or not self._fits(load, shape):
                if source is None:
                    return None
                load = self._newest_mask_path(source, image, shape)
            try:
                # the original stays the source of the edits
                self.set_mask(state, load, source_path=source or self._drawn_mask_path(image, shape))
                return str(load)
            except Exception:
                return None   # unreadable → leave as it is

    def sidecar_mask_2d(self, state: SessionState) -> Optional[np.ndarray]:
        """The labels of a 2D image's ``*_masks`` sidecar (its ``*_edited``
        sibling if there is one, as for a volume), or None: not a 2D image, or no
        sidecar of its shape."""
        if state.current_volume is not None or state.current_image is None:
            return None
        image, shape = state.current_path, state.current_image.shape[:2]
        source = self._auto_mask_path(image, shape)
        if source is None:
            return None
        path = self._newest_mask_path(source, image, shape)
        try:
            return _file_labels(_read_array(path).reshape(shape))
        except Exception:
            return None

    def _own_mask_path(self, image: Path, shape) -> Optional[Path]:
        """As ``_auto_mask_path``, but never OCDKIT_VIEWER_SAMPLE_MASKS of another image."""
        names, mask = self._mask_names(image), self._auto_mask_path(image, shape)
        return mask if mask in names else next((path for path in names if self._fits(path, shape)), None)

    def mask_version(self, image: Path, shape, known: str = "", *, read: bool = False) -> str:
        """Which cells the mask file of a 2D *image* holds: "" without a file, else its stamp
        and, with *read*, a checksum of the cells. The answer is *known* if that still holds,
        also with another stamp: a network drive can change it when nobody has written the file."""
        source = self._own_mask_path(image, shape)
        if source is None:
            return ""
        path = self._newest_mask_path(source, image, shape)
        parts = known.split(".")
        old_stamp, old_checksum = parts[:3], parts[3] if len(parts) > 3 else None
        try:
            stamp = [str(n) for n in _Seen.stamp_of(path)]
            if stamp == old_stamp:
                return known
            if not (read or old_checksum):
                return ".".join(stamp)
            checksum = str(_Seen.checksum_of(_read_array(path)))
        except FileNotFoundError:
            return ""
        except Exception:                 # nobody knows what it holds
            return "unreadable"
        return known if checksum == old_checksum else ".".join((*stamp, checksum))

    def save_labels(self, state: SessionState, image: Path, labels: np.ndarray, *,
                    has_folder: bool = True, base: Optional[str] = None) -> dict[str, Any]:
        """Write the cell labels of a 2D *image* to a TIFF beside it: ``foo_masks.tif`` if it
        has no mask file yet, and for as long as that file holds what this session wrote. A
        mask file that was there before stays as it is, and its ``*_edited`` sibling is
        written. Without *has_folder* the image is in no folder of the user. Returns the
        answer of :meth:`_saved`, with the ``version`` of the new file.

        *base* is the :meth:`mask_version` that the page has started from. If the file holds
        other cells by now, from another window for example, nothing is written and
        MaskFileChanged is raised."""
        labels = _narrow_labels(labels)
        new = self._drawn_mask_path(image, labels.shape)
        if not has_folder:
            return self._saved(new.name, labels, None)
        checksum, version = _Seen.checksum_of(labels), ""

        def is_own() -> bool:
            return new in state.own_masks and state.own_masks[new].is_in(new)

        def write() -> Path:
            nonlocal version
            path, stamp = write_file()
            version = _Seen(path, stamp, checksum).version
            return path

        def write_file() -> tuple[Path, tuple]:
            # (a page that has seen a newer file than *new* goes on in that one, which is shown)
            if mask in (None, new) and (base is None or shown in (None, new)):
                try:
                    stamp = self._write_mask_atomic(new, labels, is_own, **_LABEL_TIFF)
                    state.own_masks[new] = _Seen(new, stamp, checksum)
                    return new, stamp
                except _NotReplaced:      # from now on all goes to the sibling, which is found first
                    state.own_masks.pop(new, None)
            dest = self._free_mask_path(mask or new, image, labels.shape)
            return dest, self._write_mask_atomic(dest, labels, **_LABEL_TIFF)

        # a second Save must find what the first one made, also one from another browser
        with state.save_lock, _WRITE_LOCKS(image):
            mask = self._own_mask_path(image, labels.shape)
            shown = mask and self._newest_mask_path(mask, image, labels.shape)
            if mask and base is not None and self.mask_version(image, labels.shape, base) != base:
                now = self.mask_version(image, labels.shape, read=True)
                if now and now.split(".")[-1] != str(checksum):
                    raise MaskFileChanged(f"{shown.name} has been changed since, for example in another window",
                                          detail={"version": now})
            answer = self._saved((self._edited_mask_path(mask) if mask else new).name, labels, write)
            return {**answer, "version": version} if "path" in answer else answer

    @staticmethod
    def _saved(name: str, labels: np.ndarray, write: Optional[Callable[[], Path]]) -> dict[str, Any]:
        """Save *labels* with *write*, which returns the file, and return the answer to the
        Save button: the number of ``cells`` and the ``path``. Without *write*, or if there
        is no place for the file, there is no path but the file itself: a ``name`` for it
        (that of the file in its place, if there is one), its bytes (``tiff``, base64), and
        the ``reason``."""
        import fastremap
        import tifffile
        result: dict[str, Any] = {"cells": int(np.count_nonzero(fastremap.unique(labels)))}
        reason = "This image has no folder on the server."
        if write is not None:
            try:
                return {**result, "path": str(write())}
            except _NotReplaced as exc:
                name = Path(exc.filename).name
                reason = f"{name} {exc.strerror}."
            except OSError as exc:
                if exc.errno not in _NO_FOLDER:
                    raise
                reason = f"The folder of the image cannot be written ({exc.strerror})."
        buffer = io.BytesIO()
        tifffile.imwrite(buffer, _narrow_labels(labels), **_LABEL_TIFF)
        return {**result, "name": name, "reason": reason,
                "tiff": base64.b64encode(buffer.getvalue()).decode("ascii")}

    def _maybe_auto_mask(self, state: SessionState) -> None:
        """Auto-attach a sidecar/env mask to a freshly loaded volume (best effort).
        If a prior ``*_edited`` autosave exists, resume from it instead of the
        original — so reopening the volume continues your edits automatically."""
        self._attach_mask(state, None, None, None)
        self.try_auto_mask(state)

    def _images_around(self, path: Path) -> list[Path]:
        """The images to step through from *path*: those of its folder, or for an upload
        all that its session has sent."""
        folders = upload_folders(path) if is_upload(path) else [path.parent]
        return [image for folder in folders for image in self._list_directory_images(folder)]

    def _list_directory_images(self, directory: Path) -> list[Path]:
        """Images in *directory*, without the sidecars of images listed next to
        them (``foo_masks.tif``, ``foo_flows.tif``, ...), which load with their
        image rather than as images of their own. A sidecar whose image is not
        in the folder is still listed."""
        try:
            files = [
                p
                for p in sorted(directory.iterdir())
                if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
            ]
        except FileNotFoundError:
            return []
        names = {name for p in files for name in (p.stem, p.name)}

        def is_sidecar(p: Path) -> bool:
            for suffix in _SIDECAR_SUFFIXES:
                if p.stem.endswith(suffix) and p.stem[: -len(suffix)] in names:
                    return True
            return False

        return [p for p in files if not is_sidecar(p)]

    def set_image(self, state: SessionState, path: Optional[Path]) -> None:
        if path is not None:
            path = _absolute(path)          # so the file list is that of the folder it was opened from
            if not path.exists():
                raise FileNotFoundError(path)
            image, is_rgb, is_volume, source = self._load_image_from_path(path)
            directory = path.parent
            files = self._images_around(path)
        else:
            image = load_image_uint8(as_rgb=True)
            is_rgb = image.ndim == 3 and image.shape[-1] >= 3
            is_volume = False
            source = None
            directory = None
            files = []
        with self._replacing(state):
            state.current_path = path
            state.lost_image = None
            state.directory = directory
            state.files = files
            self._apply_image(state, image, is_rgb, is_volume, source)
            self._maybe_auto_mask(state)
        self._store_save(state)   # survive server restart / --reload

    def build_config(
        self, state: SessionState, *, embed_image: bool = True
    ) -> dict[str, Any]:
        image = state.current_image if state.current_image is not None else load_image_uint8(as_rgb=True)
        is_rgb = state.image_is_rgb
        height, width = image.shape[:2]
        if not state.encoded_image:
            state.encoded_image = self._encode_image(image, is_rgb=is_rgb)
        directory_entries: list[dict[str, Any]] = []
        index = None
        if state.current_path and state.files:
            for i, item in enumerate(state.files):
                is_current = item == state.current_path
                if is_current:
                    index = i
                directory_entries.append(
                    {
                        "name": item.name,
                        "path": str(item),
                        "isCurrent": is_current,
                    }
                )
        config: dict[str, Any] = {
            "sessionId": state.session_id,
            "width": int(width),
            "height": int(height),
            **display_config(),
            "imagePath": str(state.current_path) if state.current_path else None,
            "imageName": state.current_path.name if state.current_path else "Sample Image",
            "directoryEntries": directory_entries,
            "directoryIndex": index,
            "directoryPath": str(state.directory) if state.directory else None,
            "hasPrev": bool(index is not None and index > 0),
            "hasNext": bool(index is not None and index < len(state.files) - 1),
            "isRgb": is_rgb,
            "lostImage": state.lost_image,
        }
        if state.current_volume is not None:
            config["isVolume"] = True
            config["volumeDepth"] = int(state.current_volume.shape[0])
            config["volumeShape"] = [int(s) for s in state.current_volume.shape]  # [D, H, W]
            config["voxelSize"] = voxel_size(state.current_path)   # [z, y, x] or None
            config["currentSlice"] = int(state.volume_slice)
            config["hasVolumeMask"] = state.current_mask_volume is not None
        else:
            config["isVolume"] = False
            config["hasVolumeMask"] = False
            # a *_masks file next to the image: the page loads it (GET /api/sidecar_mask)
            # when the image opens without labels of its own
            config["hasSidecarMask"] = (state.current_path is not None
                                        and self._auto_mask_path(state.current_path, (height, width)) is not None)
            config["maskVersion"] = ("" if state.current_path is None or is_upload(state.current_path)
                                     else self.mask_version(state.current_path, (height, width)))
            # the edits made here before: the page fetches them (GET /api/state/{key})
            key = state.edits_key()
            config["savedState"] = {"key": key, "exists": STATE_STORE.exists(key)}
        if embed_image:
            config["imageDataUrl"] = state.encoded_image
        else:
            config["imageUrl"] = f"/api/image/{state.session_id}?t={int(time.time() * 1000)}"
        return config

    def encode_slice_png(self, state: SessionState, z: int, axis: int = 0) -> Optional[bytes]:
        """PNG bytes for slice ``z`` along ``axis`` (0=Z, 1=Y, 2=X), or None.

        Updates ``state.volume_slice`` for the Z axis so the config stays in sync.
        """
        vol = state.current_volume
        if vol is None:
            return None
        axis = int(axis) % 3
        z = max(0, min(int(z), vol.shape[axis] - 1))
        if axis == 0:
            state.volume_slice = z
        sl = np.ascontiguousarray(np.take(vol, z, axis=axis))
        return self._encode_image_bytes(sl, is_rgb=False)

    def ensure_ncolor(self, state: SessionState) -> Optional[np.ndarray]:
        """Stable ncolor group volume. The label→group map is cached and kept
        FIXED across edits, so existing cells never change color when you draw;
        only NEW labels are assigned a (non-conflicting) group incrementally.
        Computed once on the whole 3D volume so 2D slices and 3D match. This is the
        only place that reads the whole mask: an edit updates what is found here
        (``_apply_edit``). Caller holds the lock of the session."""
        mv = state.current_mask_volume
        if mv is None:
            return None
        if state.current_ncolor_volume is not None and state.label_group is not None:
            return state.current_ncolor_volume
        import fastremap
        from scipy import ndimage
        labels, first, counts = fastremap.unique(mv.reshape(-1), return_index=True, return_counts=True)
        codes, code_of = fastremap.renumber(mv, in_place=False)   # 1..n, whatever the labels are
        boxes = ndimage.find_objects(codes)
        labels = labels.tolist()
        state.label_count = {lab: n for lab, n in zip(labels, counts.tolist()) if lab}
        state.label_box = {lab: boxes[code_of[lab] - 1] for lab in state.label_count}
        known = {lab: g for lab, g in (state.label_group or {}).items() if lab in state.label_count}
        if known:
            known = color_new_cells(mv, state.label_count.keys() - known.keys(), known)
        elif state.label_count:
            # first time: a full ncolor pass seeds the stable map
            try:
                import ncolor
                groups = np.asarray(ncolor.label(mv)).reshape(-1)[first].tolist()
            except Exception:
                groups = [((lab - 1) % 7) + 1 for lab in labels]
            known = {lab: g or 1 for lab, g in zip(labels, groups) if lab}
        state.label_group = known
        lut = np.zeros(len(boxes) + 1, dtype=np.int64)
        for lab, g in state.label_group.items():
            lut[code_of[lab]] = g
        state.current_ncolor_volume = _narrow_labels(lut)[codes]
        return state.current_ncolor_volume

    @_locked
    def ncolor_map(self, state: SessionState):
        """label → ncolor group as a list indexed by label (0 unused). Lets the
        2D view color each label by its volume-consistent group while keeping the
        label itself as the editable source of truth."""
        if self.ensure_ncolor(state) is None:
            return None
        out = [0] * (max(state.label_group, default=0) + 1)
        for lab, g in state.label_group.items():
            out[lab] = g
        return out

    # ----- edits: each works out the new labels of a box and hands them to _record_edit

    def _editable_mask(self, state: SessionState) -> np.ndarray:
        """The mask of the loaded volume, a new empty one if it has none."""
        if state.current_volume is None:
            raise ValueError("no volume loaded")
        if state.current_mask_volume is None:
            state.current_mask_volume = np.zeros(state.current_volume.shape, np.uint32)
        self.ensure_ncolor(state)
        return state.current_mask_volume

    @staticmethod
    def _touching(state: SessionState, box: tuple, cell: np.ndarray, group: int, structure=None) -> list:
        """The labels of color *group* next to the voxels *cell* of *box*, sorted.
        *structure* says which neighbors count (default: the 6 that share a face)."""
        from scipy import ndimage
        mv = state.current_mask_volume
        outer = _grown(box, 1, mv.shape)
        inside = np.zeros([s.stop - s.start for s in outer], bool)
        inside[_within(box, outer)] = cell
        border = ndimage.binary_dilation(inside, structure) & ~inside
        return [lab for lab in np.unique(mv[outer][border]).tolist() if state.label_group.get(lab) == group]

    def _paint(self, state: SessionState, box: tuple, stroke: np.ndarray, group: int,
               label: Optional[int], structure=None) -> int:
        """Paint the voxels *stroke* of *box*: with cell *label* exactly when one is
        given, else with color *group*, merged into the cells of that color it touches.
        0 erases. Returns the label painted."""
        group, groups, merged = int(group), {}, []
        if label is not None:
            target = max(0, int(label))            # identity: exactly this cell (a new one gets a free group)
        elif group <= 0:
            target = 0
        else:
            # adjacent cells already of this color → extend/merge them, else a new
            # region of the SAME color (the chosen color is never changed)
            same = self._touching(state, box, stroke, group, structure)
            target = same[0] if same else max(state.label_group, default=0) + 1
            merged = same[1:]                      # a stroke bridging two same-color cells merges them
            groups[target] = group
        _check_label(max(target, group))
        whole = _union([box, *(state.label_box[lab] for lab in merged)])
        labels = state.current_mask_volume[whole].astype(np.uint32)
        for lab in merged:
            labels[labels == lab] = target
        labels[_within(box, whole)][stroke] = target
        self._record_edit(state, whole, labels, groups)
        return target

    @_locked
    def paint_sphere(self, state: SessionState, z: int, axis: int, group: int,
                     radius: int, footprint: np.ndarray, label: Optional[int] = None) -> int:
        """Paint a stroke in ncolor COLOR space. The footprint is painted with
        ncolor ``group`` (the selected colour) and MERGED into adjacent cells of
        the same group (extending them) — "merge by visible colour". An isolated
        stroke becomes a region of that *same* colour (never auto-recoloured).
        ``group == 0`` erases.

        With ``label`` given (the shuffled / sequential coloring modes, where the
        viewer shows cell labels instead of color groups) the stroke writes that
        cell label exactly, with no color merge; ``label == 0`` erases.

        When ``radius > 0`` the stroke is extruded into a TRUE Euclidean ball
        (cross-section radius ``sqrt(R²-k²)`` at slice offset k), not the diamond
        the old iterative cityblock erosion produced. Returns the affected label.
        """
        mv = self._editable_mask(state)
        from scipy import ndimage
        axis = int(axis) % 3
        R = max(0, int(radius))
        if not footprint.any():
            return 0
        crop = _grown(_bounds(footprint), max(1, R), footprint.shape)   # as far as the stroke reaches
        footprint = footprint[crop]

        # Slices to paint: a TRUE Euclidean ball. Find the stroke's medial axis
        # (centreline) and, at slice offset k, dilate it by radius sqrt(R²-k²) —
        # cross-sections shrink as a sphere, giving a ball (or a swept ball / capsule
        # for a dragged stroke), not the octahedral diamond cityblock erosion gives.
        if R > 0:
            edt = ndimage.distance_transform_edt(footprint)
            # The medial axis = the RIDGE of the EDT (its local maxima), so EVERY
            # section of the stroke contributes to the z-extrusion: thick dabs, thin
            # connectors from fast motion, and clipped slivers at the canvas edge
            # alike. A global depth threshold missed anything shallower than it,
            # leaving those sections a single 2D plane.
            core = (edt >= 0.5) & (edt >= ndimage.maximum_filter(edt, size=3))
            dist_to_core = ndimage.distance_transform_edt(~core)
        offset = np.abs(np.arange(mv.shape[axis]) - int(z))
        planes = np.flatnonzero(offset < max(1, R))
        if not planes.size:
            return 0
        stroke = np.stack([dist_to_core <= (R * R - k * k) ** 0.5 if k else footprint   # disk of radius sqrt(R²-k²)
                           for k in offset[planes].tolist()], axis=axis)
        box = (*crop[:axis], slice(int(planes[0]), int(planes[-1]) + 1), *crop[axis:])
        in_plane = ndimage.generate_binary_structure(3, 1)      # cells above and below do not count as adjacent
        np.moveaxis(in_plane, axis, 0)[[0, 2]] = False
        return self._paint(state, box, stroke, group, label, in_plane)

    @staticmethod
    def ball_stroke_mask(shape, centers, radius: float, snap: bool = False):
        """The voxels a 3D brush stroke paints: the union of balls of ``radius``
        (voxels) around each center, swept between consecutive centers so a fast
        drag leaves no gaps. Centers are continuous ``[x, y, z]`` voxel-index
        coordinates (a voxel's center is ``i + 0.5``); with ``snap`` each center
        moves to its voxel's center. A voxel is painted when its center is within
        ``radius`` of a center. Returns ``(mask, (z0, y0, x0))``: a bool array for
        the stroke's bounding box (clipped to ``shape`` = (Z, Y, X)) and its origin,
        or ``(None, None)`` when nothing lands inside the volume."""
        R = max(0.5, float(radius))
        pts = _points(centers, "a stroke")
        if max(R, np.abs(pts).max()) > 10 * max(shape):   # (the sweep takes one step per half radius)
            raise ValueError("the stroke is far outside the volume")
        if snap:
            pts = np.floor(pts) + 0.5
        if len(pts) > 1:                                  # sweep: samples <= R / 2 apart
            seg = [pts[:1]]
            for a, b in zip(pts[:-1], pts[1:]):
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / (0.5 * R))))
                seg.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
            pts = np.concatenate(seg)
        Z, Y, X = (int(v) for v in shape)
        lo = np.floor(pts.min(0) - R).astype(int)         # x, y, z
        hi = np.ceil(pts.max(0) + R).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [X, Y, Z])
        if np.any(hi <= lo):
            return None, None
        mask = np.zeros((hi - lo)[::-1], bool)
        for c in pts:                                     # each ball in its own box: a long stroke has a large one
            b0 = np.clip(np.floor(c - R).astype(int), lo, hi)
            b1 = np.clip(np.ceil(c + R).astype(int), lo, hi)
            x, y, z = (np.arange(b0[k], b1[k]) + 0.5 - c[k] for k in range(3))
            ball = tuple(slice(b0[k] - lo[k], b1[k] - lo[k]) for k in (2, 1, 0))
            mask[ball] |= x ** 2 + y[:, None] ** 2 + z[:, None, None] ** 2 <= R * R
        if not mask.any():
            return None, None
        return mask, (int(lo[2]), int(lo[1]), int(lo[0]))

    @_locked
    def paint_balls(self, state: SessionState, centers, radius: float, group: int,
                    snap: bool = False, label: Optional[int] = None) -> int:
        """A 3D-view brush stroke: paint the union of balls (``ball_stroke_mask``)
        with ncolor ``group``, merged into adjacent cells of the same colour exactly
        as ``paint_sphere`` does (group 0 erases), or with cell ``label`` exactly
        when one is given. One undo entry per stroke. Returns the affected label."""
        mv = self._editable_mask(state)
        stroke, origin = self.ball_stroke_mask(mv.shape, centers, radius, snap)
        if stroke is None:
            return 0
        box = tuple(slice(o, o + n) for o, n in zip(origin, stroke.shape))
        return self._paint(state, box, stroke, group, label)

    # ----- whole-cell ops: 3D colour picker + 3D fill (merge / delete) -----

    @staticmethod
    def _voxel(mv: np.ndarray, z: int, axis: int, y: int, x: int) -> Optional[tuple]:
        """The index of row *y* and column *x* on slice *z* along *axis*, None outside *mv*."""
        voxel = [y, x]
        voxel.insert(axis % 3, z)
        return tuple(voxel) if all(0 <= v < n for v, n in zip(voxel, mv.shape)) else None

    @_locked
    def label_at(self, state: SessionState, z: int, axis: int, y: int, x: int):
        """The (label, group) at a voxel — the 3D colour picker. Picks a whole
        cell's identity + colour from one click on any slice/axis."""
        mv = state.current_mask_volume
        if mv is None:
            return 0, 0
        voxel = self._voxel(mv, z, axis, y, x)
        if voxel is None:
            return 0, 0
        lab = int(mv[voxel])
        self.ensure_ncolor(state)
        return lab, int((state.label_group or {}).get(lab, 0))

    @_locked
    def fill_cell(self, state: SessionState, z: int, axis: int, y: int, x: int,
                  group: int = -1, target_label: int = 0, erase: bool = False) -> int:
        """Fill from a 2D-slice click — acts on the CONNECTED COMPONENT under the
        cursor (the contiguous region), not every voxel that merely shares the
        label (a spacetime label can span disconnected blobs across time)."""
        mv = state.current_mask_volume
        if mv is None:
            return 0
        voxel = self._voxel(mv, z, axis, y, x)
        if voxel is None:
            return 0
        return self._fill_component(state, voxel, group=group,
                                    target_label=target_label, erase=erase)

    @_locked
    def fill_ray(self, state: SessionState, ro, rd, box_min, box_max,
                 group: int = -1, target_label: int = 0, erase: bool = False) -> int:
        """3D-view fill: ray-pick the cell under the cursor, then fill its connected
        component (contiguous region only)."""
        voxel = self._march_ray(state, ro, rd, box_min, box_max)
        if voxel is None:
            return 0
        return self._fill_component(state, voxel, group=group,
                                    target_label=target_label, erase=erase)

    def _fill_component(self, state: SessionState, voxel, group: int = -1,
                        target_label: int = 0, erase: bool = False) -> int:
        """Core op restricted to the connected component of the clicked label that
        contains ``voxel`` = (vz, vy, vx). Only the contiguous region is deleted /
        merged / recoloured. An isolated recolour splits the component into its own
        new cell so other components of the label keep their identity."""
        from scipy import ndimage
        mv = state.current_mask_volume
        L = int(mv[voxel])
        if L <= 0:
            return 0
        self.ensure_ncolor(state)
        box = state.label_box[L]
        comp, _ = ndimage.label(mv[box] == L, structure=np.ones((3, 3, 3), dtype=int))
        cell = comp == comp[tuple(v - s.start for v, s in zip(voxel, box))]   # the contiguous piece only
        return self._fill(state, L, cell, group, target_label, erase)

    @_locked
    def fill_label(self, state: SessionState, label: int, group: int = -1,
                   target_label: int = 0, erase: bool = False) -> int:
        """Whole-cell 3D op on label ``label`` (its entire extent across the volume):

        - ``erase`` → delete the cell.
        - ``target_label > 0`` → merge into that label (identity merge; non-touching OK).
        - else ``group >= 0`` → recolour, colour-merging into a touching same-colour cell."""
        L = int(label)
        if self.ensure_ncolor(state) is None or L not in state.label_count:
            return 0
        return self._fill(state, L, state.current_mask_volume[state.label_box[L]] == L,
                          group, target_label, erase)

    def _fill(self, state: SessionState, label: int, cell: np.ndarray, group: int,
              target_label: int, erase: bool) -> int:
        """Erase, merge, or recolor the voxels *cell* of *label* (a mask of the label's
        box): all of them, or one piece. Returns the label they have then."""
        box, group, target, groups = state.label_box[label], int(group), int(target_label), {}
        if erase:
            target = 0
        elif target > 0 and target != label:       # identity merge into the picked cell
            if group > 0 and target not in state.label_group:
                groups[target] = group             # (one new to the volume with no color given gets a free group)
        elif group <= 0:
            return label                           # no color/target → nothing to do
        else:
            same = self._touching(state, box, cell, group)
            if same:
                target = same[0]                   # color-merge into a touching same-color cell
            elif np.count_nonzero(cell) == state.label_count[label]:
                target = label                     # isolated → just recolor the cell
            else:
                target = max(state.label_group) + 1   # only a piece → split it into a new cell of that color
            groups[target] = group
        _check_label(max(target, group))
        labels = state.current_mask_volume[box].astype(np.uint32)
        labels[cell] = target
        self._record_edit(state, box, labels, groups)
        return target

    @_locked
    def clear_mask(self, state: SessionState) -> bool:
        """Remove every label of the volume, as one undo step. Returns whether it had any."""
        if self.ensure_ncolor(state) is None or not state.label_box:
            return False
        box = _union(state.label_box.values())
        self._record_edit(state, box, np.broadcast_to(np.uint8(0), [s.stop - s.start for s in box]))
        return True

    @_locked
    def clear_check(self, state: SessionState) -> dict[str, Any]:
        """What ``clear_mask`` would do: remove that many ``cells``, in a step that is
        ``kept`` in the undo history or that takes more memory than all of it may. Such a
        step pushes out the ones before it, and the next edit pushes it out in turn."""
        count = {} if self.ensure_ncolor(state) is None else state.label_count
        if not count:
            return {"cells": 0, "kept": True}
        voxels = math.prod(s.stop - s.start for s in _union(state.label_box.values()))
        codes = sum(count.values()) * np.min_scalar_type(len(count) - 1).itemsize if len(count) > 1 else 1
        return {"cells": len(count), "kept": -(-voxels // 8) + codes + 1 <= self.UNDO_BYTES}   # (_Edit.nbytes)

    def _march_ray(self, state: SessionState, ro, rd, box_min, box_max):
        """March a world-space ray exactly as the render shader (n = (p-boxMin)/span,
        sample mv[z,y,x]); return the first labelled voxel ``(vz, vy, vx)`` or None.
        Identical coordinate math → the hit is the cell drawn under the cursor."""
        mv = state.current_mask_volume
        if mv is None:
            return None
        NZ, NY, NX = mv.shape
        dims = np.array([NX, NY, NZ], dtype=np.float64)
        (ro,), (rd,), (bmin,), (bmax,) = (_points(value, name)[:1] for value, name in (
            (ro, "ro"), (rd, "rd"), (box_min, "boxMin"), (box_max, "boxMax")))
        n = np.linalg.norm(rd)
        span = bmax - bmin
        if n == 0 or not span.all():
            return None
        rd = rd / n
        inv = 1.0 / np.where(rd == 0, 1e-9, rd)
        t1 = (bmin - ro) * inv
        t2 = (bmax - ro) * inv
        tnear = max(0.0, float(np.max(np.minimum(t1, t2))))
        tfar = float(np.min(np.maximum(t1, t2)))
        if tnear > tfar:
            return None
        # Amanatides-Woo voxel DDA, the same traversal (entry point, tie-breaking,
        # first labeled voxel) as raymarch_compute.wgsl, so the picked cell is the
        # one drawn under the cursor. A fixed-step march can skip a voxel corner the
        # DDA enters (or vice versa) and pick a neighboring cell.
        res = [float(NX), float(NY), float(NZ)]
        dv, p0, vox, stp, tdel, tmax = [0.0] * 3, [0.0] * 3, [0] * 3, [0] * 3, [0.0] * 3, [0.0] * 3
        for k in range(3):
            d = float(rd[k]) / float(span[k]) * res[k]
            dv[k] = 1e-8 if abs(d) < 1e-8 else d
            p0[k] = (float(ro[k]) + float(rd[k]) * tnear - float(bmin[k])) / float(span[k]) * res[k]
            vox[k] = int(min(max(math.floor(p0[k]), 0), int(res[k]) - 1))
            stp[k] = 1 if dv[k] > 0 else -1
            tdel[k] = abs(1.0 / dv[k])
            tmax[k] = (vox[k] + (1 if stp[k] > 0 else 0) - p0[k]) / dv[k]
        n = [NX, NY, NZ]
        for _ in range(NX + NY + NZ + 3):
            if int(mv[vox[2], vox[1], vox[0]]) > 0:       # vox = (x, y, z) → mv[z, y, x]
                return (vox[2], vox[1], vox[0])
            k = 0 if (tmax[0] < tmax[1] and tmax[0] < tmax[2]) else (1 if tmax[1] < tmax[2] else 2)
            vox[k] += stp[k]
            tmax[k] += tdel[k]
            if vox[k] < 0 or vox[k] >= n[k]:
                break
        return None

    @_locked
    def pick_ray(self, state: SessionState, ro, rd, box_min, box_max):
        """3D pick (read-only): the first labelled cell under the cursor →
        ``(label, group, [x, y, z])`` (or 0s for a miss)."""
        voxel = self._march_ray(state, ro, rd, box_min, box_max)
        if voxel is None:
            return 0, 0, None
        self.ensure_ncolor(state)
        vz, vy, vx = voxel
        lab = int(state.current_mask_volume[vz, vy, vx])
        return lab, int((state.label_group or {}).get(lab, 0)), [vx, vy, vz]

    # ----- undo / redo (server is the single source of truth) -------------

    UNDO_LIMIT = 100
    UNDO_BYTES = 256 * 2**20         # drop the oldest steps of large edits earlier than that

    def _record_edit(self, state: SessionState, box: tuple, labels: np.ndarray, groups: Optional[dict] = None) -> None:
        """Commit an edit, the only way to change the mask: *labels* are the new
        contents of *box*, and *groups* the colors that the edit gives to labels. Finds
        what changed, applies it, and records it as one undo step (a new edit forks
        history, so there is nothing to redo)."""
        groups = groups or {}
        inside = state.current_mask_volume[box]
        changed = inside != labels
        tight = _bounds(changed)
        changed = changed[tight]
        before, after = _Values(inside[tight][changed]), _Values(labels[tight][changed])
        if changed.size:
            _check_label(after.labels[-1])
        involved = {*before.labels.tolist(), *after.labels.tolist(), *groups}

        def colors():
            return {lab: state.label_group[lab] for lab in involved if lab in state.label_group}

        groups_before = colors()
        if not changed.size and all(groups_before.get(lab) == g for lab, g in groups.items()):
            return                                  # no-op edit: don't pollute history
        box = tuple(slice(b.start + t.start, b.start + t.stop) for b, t in zip(box, tight))
        self._apply_edit(state, box, changed, before, after, groups)
        stack = state.undo_stack = state.undo_stack or []
        stack.append(_Edit(box, np.packbits(changed), before, after, groups_before, colors()))
        while len(stack) > 1 and (len(stack) > self.UNDO_LIMIT
                                  or sum(edit.nbytes for edit in stack) > self.UNDO_BYTES):
            stack.pop(0)
        state.redo_stack = []

    def _apply_edit(self, state: SessionState, box: tuple, changed: np.ndarray, old: _Values,
                    new: _Values, groups: dict) -> None:
        """Replace the labels *old* by *new* at the *changed* voxels of *box* and give
        labels the colors *groups*. Keeps the counts, boxes, and groups of the labels
        and the group volume in step, at the cost of the edit, not of the volume."""
        if changed.size:
            state.current_mask_volume = _holding(state.current_mask_volume, int(new.labels[-1]))
            state.current_mask_volume[box][changed] = new.labels[new.codes]
            self.schedule_autosave(state)
        if not state.label_group and not groups:
            state.current_ncolor_volume = None      # the first cells of a mask are colored together
            self.ensure_ncolor(state)
            return
        count, boxes, color = state.label_count, state.label_box, state.label_group
        found = new.boxes(changed, [s.start for s in box])
        for lab, n in new.cells():
            count[lab] = count.get(lab, 0) + n
            boxes[lab] = _union([found[lab], boxes.get(lab, found[lab])])
        recolored = [lab for lab, g in groups.items() if color.get(lab, g) != g]
        color.update(groups)
        added = [lab for lab, _ in new.cells() if lab not in color]
        if added:
            near = state.current_mask_volume[_grown(box, 1, state.current_mask_volume.shape)]
            color = state.label_group = color_new_cells(near, added, color)
        for lab, n in old.cells():
            count[lab] -= n
            if not count[lab]:                      # none of it is left
                del count[lab], boxes[lab], color[lab]
        lut = np.array([color.get(lab, 0) for lab in new.labels.tolist()], np.int64)
        highest = max([int(lut.max(initial=0)), *(color[lab] for lab in recolored)])
        gv = state.current_ncolor_volume = _holding(state.current_ncolor_volume, highest)
        if changed.size:
            gv[box][changed] = lut[new.codes]
        for lab in recolored:
            gv[boxes[lab]][state.current_mask_volume[boxes[lab]] == lab] = color[lab]

    def _step(self, state: SessionState, back: bool) -> bool:
        """Undo the last edit (*back*), or redo the last one undone."""
        state.undo_stack, state.redo_stack = state.undo_stack or [], state.redo_stack or []
        source, sink = (state.undo_stack, state.redo_stack) if back else (state.redo_stack, state.undo_stack)
        if not source:
            return False
        self.ensure_ncolor(state)
        edit = source[-1]
        shape = [s.stop - s.start for s in edit.box]
        changed = np.unpackbits(edit.changed, count=math.prod(shape)).reshape(shape).astype(bool)
        if back:
            self._apply_edit(state, edit.box, changed, edit.after, edit.before, edit.groups_before)
        else:
            self._apply_edit(state, edit.box, changed, edit.before, edit.after, edit.groups_after)
        sink.append(source.pop())
        return True

    @_locked
    def undo(self, state: SessionState) -> bool:
        return self._step(state, back=True)

    @_locked
    def redo(self, state: SessionState) -> bool:
        return self._step(state, back=False)

    def can_undo(self, state: SessionState) -> bool:
        return bool(state.undo_stack)

    def can_redo(self, state: SessionState) -> bool:
        return bool(state.redo_stack)

    def edit_status(self, state: SessionState) -> dict[str, Any]:
        """What the page has to know after each change of the mask. ``saveError`` is why
        the edited mask could not be written to its file, or None. ``saveErrorPath`` is the
        image of that mask if it is not the one that is open now."""
        other = state.save_error and state.save_error_path != state.current_path
        return {"canUndo": self.can_undo(state), "canRedo": self.can_redo(state),
                "saveError": state.save_error,
                "saveErrorPath": str(state.save_error_path) if other else None}

    # ----- saving the edited mask to disk ----------------------------------

    SAVE_DEBOUNCE_SECONDS = float(_os.environ.get("OCDKIT_VIEWER_AUTOSAVE_DEBOUNCE", "1.2"))

    def schedule_autosave(self, state: SessionState) -> None:
        """Mark the mask as edited and (re)arm a debounce timer, so that it is written
        once edits settle. Server-driven so it survives client refresh/disconnect."""
        with state.lock:
            state.mask_unsaved = True
            if state.save_timer is not None:
                state.save_timer.cancel()
            t = threading.Timer(self.SAVE_DEBOUNCE_SECONDS, self.flush_autosave, args=(state,))
            t.daemon = True
            state.save_timer = t
            t.start()

    def flush_autosave(self, state: SessionState) -> bool:
        """Write a pending edit now. False when that failed: the edit stays pending
        and ``state.save_error`` holds the reason."""
        with state.save_lock:
            if state.mask_unsaved:
                try:
                    self.save_edited_mask(state)
                except Exception:
                    return False
            return True

    def save_edited_mask(self, state: SessionState) -> Optional[str]:
        """Write the mask to its file now, edited or not. Returns the path, or None
        when there is nothing to save. A failure is logged, kept as
        ``state.save_error``, and raised; the edit stays pending."""
        with state.save_lock:
            dest, labels = self._take_mask(state)
            if dest is None:
                return None
            self._put_mask(state, dest, labels)
            return str(self._lasting(state, dest))

    def save_mask(self, state: SessionState) -> Optional[dict[str, Any]]:
        """The Save button on a volume: :meth:`save_edited_mask` with the answer of
        :meth:`_saved`, or None when there is nothing to save."""
        with state.save_lock:
            dest, labels = self._take_mask(state)
            if dest is None:
                return None
            source, name = state.mask_source_path, dest.name
            if state.current_path is not None:
                drawn = self._drawn_mask_path(state.current_path, labels.shape)
                if not any(map(os.path.exists, (source or drawn, dest))):
                    name = drawn.name        # a download without any mask file is no edited one
            write = functools.partial(self._put_mask, state, dest, labels)
            if is_upload(dest):              # only the viewer finds that file: send it as well
                with suppress(Exception):
                    write()
                write = None
            answer = self._saved(name, labels, write)
            with state.lock:
                if state.mask_conflict and "tiff" in answer and state.save_timer is None:
                    # saved in the browser, and not edited since: opened again, the volume has the file's cells
                    state.mask_unsaved = False
            return answer

    def _take_mask(self, state: SessionState) -> tuple[Optional[Path], Optional[np.ndarray]]:
        """The file the mask is to be saved to (None: nothing to save) and a copy of its
        labels, which count as saved from now on. Caller holds ``save_lock``."""
        with state.lock:
            if state.save_timer is not None:
                state.save_timer.cancel()
                state.save_timer = None          # an edit made during the write starts another one
            dest = self._mask_destination(state)
            labels = None if dest is None else state.current_mask_volume.copy()
            state.mask_unsaved = False           # (such an edit sets it again)
            return dest, labels

    def _put_mask(self, state: SessionState, dest: Path, labels: np.ndarray) -> Path:
        """Write what ``_take_mask`` gave. Returns *dest*."""
        try:
            state.mask_seen = self._write_labels(self._lasting(state, dest), labels, state.mask_seen)
        except Exception as exc:
            state.mask_unsaved, state.mask_conflict = True, isinstance(exc, _OtherCells)
            state.save_error = f"{dest.name}: {getattr(exc, 'strerror', None) or exc}"
            state.save_error_path = state.current_path
            logger.error("could not save the edited mask %s: %s", dest, exc)
            raise
        state.mask_source_path = state.mask_source_path or self._drawn_mask_path(state.current_path, labels.shape)
        state.save_error, state.mask_conflict = None, False
        self._unwritten.pop(self._own_key(state), None)
        return dest

    def _write_labels(self, dest: Path, labels: np.ndarray, seen: Optional[_Seen]) -> _Seen:
        """Write the labels of a volume, unless *dest* holds others than were *seen* there."""
        if dest in self._unwritten:
            raise _OtherCells(dest)
        options = {}
        if STATE_STORE.holds(dest):
            make_private(dest.parent)
            options = {"put": STATE_STORE.put_file, **_LABEL_TIFF}
        stamp = self._write_mask_atomic(dest, labels, lambda: seen is not None and seen.is_in(dest), **options)
        return _Seen(dest, stamp, _Seen.checksum_of(labels))

    @contextmanager
    def _replacing(self, state: SessionState):
        """Hold the session while its image or mask is replaced, after writing a
        pending edit of the one it has."""
        with state.save_lock, state.lock:
            image, labels, kept = state.current_path, state.current_mask_volume, self._leave_mask(state)
            try:
                yield
            finally:
                if kept and state.current_path == image and state.current_mask_volume is labels:
                    self._unwritten.pop(kept, None)      # nothing came in their place: they are still
                    self.schedule_autosave(state)        # open, and must not be in their own way

    def _leave_mask(self, state: SessionState) -> Any:
        """Write the pending edit of a mask the session is about to drop. If that
        fails the labels are kept, for when the volume is opened again. Returns their key
        in ``_unwritten``, or None."""
        with state.save_lock, state.lock:
            if not self.flush_autosave(state):
                dest = self._lasting(state, self._mask_destination(state))
                others = state.mask_conflict or dest in self._unwritten
                key = self._own_key(state) if others else dest
                self._unwritten[key] = _Unwritten(
                    dest, state.current_mask_volume, state.mask_source_path, state.mask_seen)
                state.mask_unsaved = False
                return key

    def flush_all(self) -> None:
        """Write every pending edit, before the server stops."""
        with self._lock:
            states = list(self._sessions.values())
        for state in states:
            self.flush_autosave(state)
        for key in list(self._unwritten):
            kept = self._unwritten.pop(key)      # (it must not be in its own way)
            try:
                self._write_labels(kept.dest, kept.labels, kept.seen)
            except Exception as exc:
                self._unwritten[key] = kept
                logger.error("could not save the edited mask %s: %s", kept.dest, exc)

    @staticmethod
    def _write_mask_atomic(dest: Path, arr: np.ndarray, may_replace: Callable[[], bool] = lambda: True,
                           put: Optional[Callable[[Path, Path], None]] = None, **options: Any) -> tuple:
        """Write the labels to a temp file of its own, then put that in place in
        one step (with *put* if given), so neither a crash nor a second writer can corrupt
        the saved mask.
        *options* go to ``tifffile.imwrite``. Raises when it cannot be written, or when
        *dest* exists and must stay: if its labels have another shape, or if *may_replace*
        denies it. Returns the stamp of the new file."""
        import tifffile                       # volume-aware writer (imageio.imwrite is 2D-only)
        tmp = dest.with_name(f"{dest.name}.{secrets.token_hex(4)}.tmp")
        with _WRITE_LOCKS(dest):
            try:
                os.stat(dest)                 # (exists() says no as well if a drive does not answer)
                other_image = not _has_shape(dest, arr.shape)
                other_cells = not other_image and not may_replace()
            except FileNotFoundError:
                other_image = other_cells = False
            except Exception as exc:          # (damaged: what it holds is not known either)
                raise _NotReplaced(dest, f"cannot be read ({getattr(exc, 'strerror', None) or exc})") from exc
            if other_image:
                raise _NotReplaced(dest, "already exists and holds the cells of another image")
            if other_cells:
                raise _OtherCells(dest)
            try:
                tifffile.imwrite(str(tmp), arr, **options)
                stamp = _Seen.stamp_of(tmp)   # (a failure after the next step would hide it)
                (put or replace_file)(tmp, dest)
                return stamp
            except BaseException:
                with suppress(OSError):
                    tmp.unlink()
                raise

    @_locked
    def mask_slice(self, state: SessionState, z: int, axis: int = 0, kind: str = "group"):
        """Raw label bytes for mask slice ``z`` along ``axis`` →
        ``(bytes, width, height, dtype)``. ``kind='group'`` returns the ncolor
        group values (for display); ``kind='instance'`` returns identity labels."""
        src = state.current_mask_volume if kind == "instance" else self.ensure_ncolor(state)
        if src is None:
            return None
        axis = int(axis) % 3
        z = max(0, min(int(z), src.shape[axis] - 1))
        sl = np.ascontiguousarray(np.take(src, z, axis=axis))
        return sl.tobytes(), int(sl.shape[1]), int(sl.shape[0]), str(sl.dtype)

    @_locked
    def set_mask_slice(self, state: SessionState, z: int, data: bytes, dtype: str,
                       axis: int = 0) -> None:
        """Write edited label bytes back into mask slice ``z`` along ``axis``
        (creates the mask volume on the first edit): one undo step."""
        vol = state.current_volume
        if vol is None:
            raise ValueError("no volume loaded")
        axis = int(axis) % 3
        z = max(0, min(int(z), vol.shape[axis] - 1))
        box = tuple(slice(z, z + 1) if a == axis else slice(0, n) for a, n in enumerate(vol.shape))
        plane = [n for a, n in enumerate(vol.shape) if a != axis]
        labels = np.expand_dims(_narrow_labels(_pixels(data, dtype, plane)), axis)
        self._editable_mask(state)
        self._record_edit(state, box, labels)

    def encode_volume_bundle(self, state: SessionState) -> Optional[dict[str, Any]]:
        """Intensity-only 3D viewer bundle from the loaded volume, or None.

        Lets a raw (Z, Y, X) stack render in the 3D view before any
        segmentation — masks/overlays are added later via the plugin bundle.
        """
        vol = state.current_volume
        if vol is None:
            return None
        D, H, W = vol.shape
        bundle = {
            "meta": {
                "dim": 3,
                "axes": ["t", "y", "x"],
                "depth": int(D),
                "height": int(H),
                "width": int(W),
            },
            "image": _encode_array(vol),
        }
        mask = self.label_volume(state)      # the same ncolor groups as the 2D slices
        if mask is not None:
            bundle["mask"] = _encode_array(mask)
        return bundle

    def volume_histogram(self, state: SessionState) -> Optional[np.ndarray]:
        """65536-bin histogram of the whole volume at full (16-bit) precision
        (None if not a volume), so the display window can be set from exact
        percentiles of the entire stack."""
        if state.current_volume is None:
            return None
        src = state.source_u16
        if src is None or src.ndim != 3:                  # no full-precision copy: the 8-bit one, spread out
            src = np.asarray(state.current_volume, np.uint16) * 257
        parts = min(8, len(src))                          # (each holds only one set of counts)
        def counted(k):
            return sum(np.bincount(plane.ravel(), minlength=65536) for plane in src[k::parts])
        return sum(in_threads(counted, parts)).astype(np.uint32)

    def _raw_u16(self, arr: np.ndarray) -> tuple[bytes, dict[str, str]]:
        H, W = arr.shape
        headers = {"X-Shape": f"{W},{H}", "X-Dtype": "uint16", "Cache-Control": "no-store"}
        return np.ascontiguousarray(arr, dtype="<u2").tobytes(), headers

    def encode_image_raw(self, state: SessionState) -> Optional[tuple[bytes, dict[str, str]]]:
        """The 2D view's grayscale image at full precision (uint16, normalized to
        the data's min..max), or None (RGB, or no full-precision copy). For a
        volume this is the current Z slice."""
        src = state.source_u16
        if src is None:
            return None
        if state.current_volume is not None:
            if src.ndim != 3:
                return None
            sl = src[max(0, min(int(state.volume_slice), src.shape[0] - 1))]
        elif src.ndim == 2:
            sl = src
        else:
            return None
        body, headers = self._raw_u16(sl)
        if state.value_range is not None:
            headers["X-Value-Range"] = f"{state.value_range[0]!r},{state.value_range[1]!r}"
        return body, headers

    def encode_slice_raw(self, state: SessionState, z: int, axis: int = 0) -> Optional[tuple[bytes, dict[str, str]]]:
        """Slice ``z`` along ``axis`` at full precision (the uint16 twin of
        :meth:`encode_slice_png`), or None."""
        src = state.source_u16
        if state.current_volume is None or src is None or src.ndim != 3:
            return None
        axis = int(axis) % 3
        z = max(0, min(int(z), src.shape[axis] - 1))
        body, headers = self._raw_u16(np.take(src, z, axis=axis))
        if state.value_range is not None:
            headers["X-Value-Range"] = f"{state.value_range[0]!r},{state.value_range[1]!r}"
        return body, headers

    def encode_volume_raw(self, state: SessionState, kind: str = "group",
                          limit: int = 0) -> Optional[tuple[bytes, dict[str, str]]]:
        """The 3D view's volume as one binary body, or None if not a volume.

        Body = intensity normalized to [0, 1] as float16 (exactly the bytes the
        browser uploads to its r16float texture), followed by the label volume:
        ncolor groups (``kind='group'``, as in :meth:`encode_volume_bundle`) or
        the cell labels (``kind='instance'``, for the shuffled and sequential
        coloring). Headers describe the layout. Replaces the JSON bundle's gzip + base64 of the source dtype,
        which cost ~20x more to encode, transfer and decode.

        An axis of more than ``limit`` voxels (0: no limit) keeps every k-th one, in
        both parts: X-Step holds the k of each axis, X-Shape what is sent.
        """
        vol = state.current_volume
        if vol is None:
            return None
        step = _texture_step(vol.shape, limit)
        src = state.source_u16
        if src is not None and src.shape == vol.shape:
            # the full-precision copy (normalized to the data's min..max)
            f16 = (_every(src, step).astype(np.float32) * (1.0 / 65535.0)).astype(np.float16)
            lo, hi = state.value_range
        else:
            lo, hi = float(vol.min()), float(vol.max())
            sc = 1.0 / (hi - lo) if hi > lo else 0.0
            # same arithmetic as the viewer's JS path: (a - lo) * sc in float64,
            # rounded to float32, then to float16
            f16 = ((_every(vol, step).astype(np.float64) - lo) * sc).astype(np.float32).astype(np.float16)
        parts = [f16.tobytes()]
        D, H, W = f16.shape
        headers = {"X-Shape": f"{W},{H},{D}", "X-Step": "{2},{1},{0}".format(*step),
                   "X-Image": "float16", "X-Mask-Dtype": "none",
                   # data range the float16 was normalized from, so the client can map
                   # the 2D histogram window (data units) onto the texture
                   "X-Value-Range": f"{lo!r},{hi!r}", "Cache-Control": "no-store"}
        if state.current_mask_volume is not None:
            m = self.label_volume(state, kind, limit)
            parts.append(m.tobytes())
            headers["X-Mask-Dtype"] = str(m.dtype)
        return b"".join(parts), headers

    @_locked
    def label_volume(self, state: SessionState, kind: str = "group",
                     limit: int = 0) -> Optional[np.ndarray]:
        """The label volume the 3D view draws, C-contiguous and in the smallest
        uint that holds it: ncolor groups (``kind='group'``) or the cell labels
        (``kind='instance'``), at the voxels :meth:`encode_volume_raw` sends for the
        same ``limit``. None without a mask."""
        if state.current_mask_volume is None:
            return None
        g = self.ensure_ncolor(state) if kind != "instance" else None
        labels = g if g is not None else state.current_mask_volume
        # a copy: the next edit changes both volumes in place
        return np.array(_narrow_labels(_every(labels, _texture_step(labels.shape, limit))), order="C")

    def _encode_image(self, array: np.ndarray, *, is_rgb: bool) -> str:
        raw_bytes = self._encode_image_bytes(array, is_rgb=is_rgb)
        return "data:image/png;base64," + base64.b64encode(raw_bytes).decode("ascii")

    def _encode_image_bytes(self, array: np.ndarray, *, is_rgb: bool) -> bytes:
        if is_rgb and array.ndim == 3 and array.shape[-1] == 2:
            rgb = np.zeros((*array.shape[:-1], 3), dtype=array.dtype)
            rgb[..., :2] = array
            array = rgb
        return _encode_png(array)

    def navigate(self, state: SessionState, delta: int) -> Optional[Path]:
        if not state.files or state.current_path is None:
            return None
        try:
            idx = state.files.index(state.current_path)
        except ValueError:
            return None
        target = idx + delta
        if target < 0 or target >= len(state.files):
            return None
        return state.files[target]


SESSION_MANAGER = SessionManager()
