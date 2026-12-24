"""The edits made in the viewer, on disk: one file per image, in a private folder.

A file holds what the page sent, as it is, and a trailer with its revision. The page names
the revision that it started from with every save, so it never replaces edits of another
window that it has not seen.

The labels of an uploaded stack, which has no folder of its own, are here as well: a TIFF
that the server writes.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import AsyncIterable, Optional

from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from ..utils.paths import user_state
from .exceptions import APIError, NotFound

# For the edits of all images together, and so for a single save as well
MAX_STATE_BYTES = int(os.environ.get("OCDKIT_VIEWER_MAX_STATE_BYTES", str(2 * 1024**3)))

_TRAILER = struct.Struct("<Q16s8s")  # revision, the page that saved it, magic
_MAGIC = b"ocdedit1"


# The texts complete the sentence "Your edits are not saved (...)" on the page.
class EditedElsewhere(APIError):
    status_code = 409
    error = "another window has saved other edits"


class EditsTooLarge(APIError):
    status_code = 413
    error = "they are larger than the space for saved edits"


class NotStored(APIError):
    status_code = 507
    error = "the server could not write them"


def state_dir() -> Path:
    """The folder for what the viewer keeps between two runs."""
    override = os.environ.get("OCDKIT_VIEWER_STATE_DIR")
    return Path(os.path.abspath(override)) if override else user_state("ocdkit", "viewer", create=False)


def make_private(folder: Path) -> None:
    """Create *folder*, and what is missing above it, for this user only."""
    if not folder.exists():
        make_private(folder.parent)
        folder.mkdir(mode=0o700, exist_ok=True)


def replace_file(new: Path, path: Path) -> None:
    """Put the complete file *new* in the place of *path*, in one step."""
    for attempt in range(20):
        try:
            return os.replace(new, path)
        except PermissionError:  # on Windows, while another program has the old file open
            if attempt == 19:
                raise
            time.sleep(0.05)


class NewFile:
    """A file for this user only, which replaces *path* in one step once it is complete.

    Used in a ``with`` block. Without ``put_in_place`` nothing stays behind.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        make_private(path.parent)
        handle, name = tempfile.mkstemp(dir=path.parent)
        self._file = os.fdopen(handle, "wb")
        self._name = Path(name)

    def __enter__(self) -> "NewFile":
        return self

    def __exit__(self, *_: object) -> None:
        with contextlib.suppress(OSError):  # a full disk fails again here
            self._file.close()
        self._name.unlink(missing_ok=True)

    def write(self, data: bytes) -> None:
        self._file.write(data)

    def put_in_place(self) -> None:
        self._file.flush()
        os.fsync(self._file.fileno())
        self._file.close()
        replace_file(self._name, self.path)


def _read_trailer(tail: bytes) -> tuple[int, bytes]:
    """Revision and page from the end of a file, ``(0, b"")`` if it is not a complete one."""
    if len(tail) < _TRAILER.size:
        return 0, b""
    revision, page, magic = _TRAILER.unpack(tail)
    return (revision, page.rstrip(b"\0")) if magic == _MAGIC else (0, b"")


class StateStore:
    """The saved edits of all images."""

    def __init__(self, max_bytes: int = MAX_STATE_BYTES) -> None:
        self.max_bytes = max_bytes
        self._lock = threading.Lock()

    @staticmethod
    def key(image: str) -> str:
        """The name of the edits on *image*, a text that no other image has (its absolute path)."""
        return hashlib.sha256(os.fsencode(image)).hexdigest()

    def _path(self, key: str) -> Path:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise NotFound("no such image")
        return state_dir() / "edits" / key

    def labels_path(self, key: str) -> Path:
        """The file for the labels of a stack."""
        return self._path(key).with_suffix(".tif")

    def holds(self, path: Path) -> bool:
        return path.parent == state_dir() / "edits"

    def put_file(self, new: Path, path: Path) -> None:
        """Put the complete file *new* in the place of *path*, both in this folder."""
        if new.stat().st_size > self.max_bytes:
            raise EditsTooLarge()
        with self._lock:
            replace_file(new, path)
            with contextlib.suppress(OSError):
                self._trim(path)

    def exists(self, key: str) -> bool:
        return os.path.exists(self._path(key))

    def load(self, key: str) -> Optional[tuple[int, bytes]]:
        """Revision and bytes of the last save, None if there is none or its file is damaged."""
        try:
            with self._lock:
                data = self._path(key).read_bytes()
        except FileNotFoundError:
            return None
        revision, _ = _read_trailer(data[-_TRAILER.size:])
        return (revision, data[:-_TRAILER.size]) if revision else None

    def delete(self, key: str) -> None:
        with self._lock:
            self._path(key).unlink(missing_ok=True)

    async def save(self, key: str, body: AsyncIterable[bytes], base: int, page: str) -> int:
        """Store *body* and return its revision.

        *base* is the revision that the page started from, 0 for none, and *page* tells
        the pages apart.
        """
        size = 0
        try:
            with NewFile(self._path(key)) as new:
                async for chunk in body:
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise EditsTooLarge()
                    await run_in_threadpool(new.write, chunk)
                return await run_in_threadpool(self._put_in_place, new, base, page.encode()[:16])
        except (OSError, ClientDisconnect) as exc:  # a full disk, or a page that was closed
            raise NotStored(getattr(exc, "strerror", None)) from exc

    def _put_in_place(self, new: NewFile, base: int, page: bytes) -> int:
        with self._lock:
            stored, saved_by = self._stored(new.path)
            # The page's own last save is no conflict: its answer may have been lost.
            if stored and stored != base and saved_by != page:
                raise EditedElsewhere(detail={"revision": stored})
            revision = max(stored, base) + 1
            new.write(_TRAILER.pack(revision, page, _MAGIC))
            new.put_in_place()
            with contextlib.suppress(OSError):  # the edits are stored, whatever happens here
                self._trim(new.path)
        return revision

    def _stored(self, path: Path) -> tuple[int, bytes]:
        try:
            with open(path, "rb") as file:
                file.seek(max(0, os.fstat(file.fileno()).st_size - _TRAILER.size))
                return _read_trailer(file.read())
        except FileNotFoundError:
            return 0, b""

    def _trim(self, saved: Path) -> None:
        """Delete the files that were saved longest ago until the rest fits, but never *saved*."""
        files = sorted(((entry.stat(), entry.path) for entry in os.scandir(saved.parent)),
                       key=lambda file: file[0].st_mtime)
        excess = sum(stat.st_size for stat, _ in files) - self.max_bytes
        for stat, path in files:
            if excess <= 0:
                break
            if path != str(saved):
                os.unlink(path)
                excess -= stat.st_size


STATE_STORE = StateStore()
