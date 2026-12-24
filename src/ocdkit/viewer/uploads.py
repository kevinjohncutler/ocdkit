"""Images that a browser sends to the server, kept for as long as the server runs."""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import BinaryIO

UPLOAD_DIR_ENV = "OCDKIT_VIEWER_UPLOAD_DIR"

_lock = threading.Lock()
_own_dir: tempfile.TemporaryDirectory | None = None


def upload_dir() -> Path:
    """The folder for all uploads, made on first use.

    The process that made it removes it at exit. The other processes of the server
    find it in the environment: ``--reload`` replaces the one that serves the page,
    and the image that is open in the page must outlive that.
    """
    global _own_dir
    with _lock:
        if UPLOAD_DIR_ENV not in os.environ:
            _own_dir = tempfile.TemporaryDirectory(
                prefix="ocdkit_upload_", ignore_cleanup_errors=True)
            os.environ[UPLOAD_DIR_ENV] = _own_dir.name
        return Path(os.environ[UPLOAD_DIR_ENV])


def is_upload(path: Path) -> bool:
    """Whether *path* is an image that a browser sent, in no folder of the user."""
    root = os.environ.get(UPLOAD_DIR_ENV)
    return root is not None and path.resolve().is_relative_to(Path(root).resolve())


@functools.cache                       # no upload is ever changed, so each is read once
def upload_id(path: Path) -> str:
    """The name and a hash of the content of an upload. They are the same when the same
    file is sent again, while its folder is a new one each time."""
    with open(path, "rb") as file:
        return f"{hashlib.file_digest(file, 'sha256').hexdigest()} {path.name}"


def remove_uploads() -> None:
    """Remove the folder now if this process made it. The server calls this when it
    stops, because the signal that stops it can end the process without its exit steps."""
    global _own_dir
    with _lock:
        if _own_dir is not None:
            del os.environ[UPLOAD_DIR_ENV]
            _own_dir.cleanup()
            _own_dir = None


def save_upload(source: BinaryIO, name: str, batch: str = "") -> Path:
    """Write ``source`` to a file called ``name`` in a new folder. Files of the same
    ``batch`` share a folder unless the name is taken: no upload replaces another."""
    root = upload_dir()
    if batch:
        folder = root / hashlib.sha256(batch.encode("utf-8")).hexdigest()[:32]
        folder.mkdir(exist_ok=True)
    if not batch or (folder / name).exists():
        folder = Path(tempfile.mkdtemp(dir=root))
    target = folder / name
    with open(target, "xb") as out:
        try:
            shutil.copyfileobj(source, out)
        except OSError:                      # a full disk: half an image must not be listed
            out.close()
            target.unlink(missing_ok=True)
            raise
    return target
