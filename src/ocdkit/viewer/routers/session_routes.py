"""Image / session routes: open/navigate, native dialog, saved edits, raw bytes."""

from __future__ import annotations

import base64
import sys
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from ..dependencies import get_session_state
from ..exceptions import APIError, BadRequest, ImageNotOpen, NotFound, UnknownSession
from ..routes import _choose_path_osascript
from ..schemas import (
    OpenImageFolderPayload,
    OpenImagePayload,
    OpenMaskPayload,
    SessionPayload,
)
from ..session import SESSION_MANAGER, SessionState, _pixels
from ..state_store import STATE_STORE
from ..uploads import is_upload, save_upload

router = APIRouter(prefix="/api")


# ----- helpers ------------------------------------------------------------


def _native_picker(kind: str, default_location: Optional[str] = None) -> Optional[str]:
    """Open the OS-native file/folder picker (at ``default_location`` if given).
    Returns the selected path or None."""
    if sys.platform == "darwin":
        return _choose_path_osascript(kind, default_location)
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return None
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            root.update()
        except Exception:
            pass
        if kind == "file":
            return filedialog.askopenfilename(
                title="Select mask file",
                initialdir=default_location or None,
                filetypes=[
                    ("Images", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp"),
                    ("All files", "*.*"),
                ],
                parent=root,
            ) or None
        return filedialog.askdirectory(initialdir=default_location or None, parent=root) or None
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def _edit_reply(state: SessionState, **result) -> dict:
    """The answer of every route that edits the mask of a volume."""
    return {"ok": True, **result, **SESSION_MANAGER.edit_status(state)}


_OTHER_IMAGE = "another image was opened in this session; reload the page"


def _check_open(state: SessionState, image: Optional[str]) -> None:
    """Refuse a request about ``image`` (the page config's imagePath, empty for the sample)
    if the session has opened another one since, in another tab for example. None skips
    the check."""
    if image is not None and image != str(state.current_path or ""):
        raise ImageNotOpen(detail=_OTHER_IMAGE)


@contextmanager
def _checking_values():
    """Answer 400, with the reason, to a request with values that make no sense."""
    try:
        yield
    except ValueError as exc:
        raise BadRequest(detail=str(exc)) from exc
    except OverflowError as exc:
        raise BadRequest(detail="a number is too large") from exc


@contextmanager
def _editing(session_id: str, image: Optional[str]):
    """The session, held for an edit made on ``image``, so that the edit does not reach
    the mask of another one."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    with state.lock, _checking_values():
        _check_open(state, image)
        yield state


# The routes that work on a volume are plain functions: these run in worker threads, so
# that other requests do not wait for them. The body is read before that, here.


async def _raw_body(request: Request) -> bytes:
    return await request.body()


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:                         # (no JSON, or no text at all)
        body = None
    if not isinstance(body, dict):
        raise BadRequest(detail="the request must hold a JSON object")
    return body


# ----- routes -------------------------------------------------------------


@router.post("/open_image")
def api_open_image(
    payload: OpenImagePayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    try:
        if payload.path:
            SESSION_MANAGER.set_image(state, Path(payload.path))
        else:
            target = SESSION_MANAGER.navigate(
                state, 1 if payload.direction == "next" else -1
            )
            if target is None:
                raise NotFound("no_image")
            SESSION_MANAGER.set_image(state, target)
    except FileNotFoundError as exc:
        raise NotFound("file_not_found", detail=str(exc)) from exc
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    return {"ok": True, "config": config}


@router.post("/open_image_folder")
def api_open_image_folder(
    payload: OpenImageFolderPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    folder_path = Path(payload.path).expanduser().resolve()
    if folder_path.is_file():
        folder_path = folder_path.parent
    if not folder_path.exists() or not folder_path.is_dir():
        raise BadRequest("not_a_directory")
    files = SESSION_MANAGER._list_directory_images(folder_path)
    if not files:
        raise NotFound("no_images")
    target = state.current_path if (
        state.current_path and state.current_path.parent == folder_path
    ) else files[0]
    SESSION_MANAGER.set_image(state, target)
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    return {"ok": True, "config": config}


@router.post("/select_image_file")
def api_select_image_file(
    payload: SessionPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    file_path = _native_picker("file")
    if not file_path:
        raise BadRequest("cancelled")
    path_obj = Path(file_path).expanduser().resolve()
    if not path_obj.exists() or not path_obj.is_file():
        raise NotFound("file_not_found")
    SESSION_MANAGER.set_image(state, path_obj)
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    return {"ok": True, "config": config}


@router.post("/upload_image")
def api_upload_image(
    sessionId: str = Form(...),
    file: UploadFile = File(...),
    batch: str = Form(""),
) -> dict:
    """Accept a browser-uploaded image, save it to scratch, open it as the
    current image. Used by the client-side file picker so remote viewers
    work without a server-side native dialog (which needs a display).

    Each upload gets its own folder, so that images with the same name, and the
    cells saved for them, stay apart. The images of one picked folder come with the
    same ``batch`` and share a folder. Prev and next step through all that this session
    has sent."""
    state = SESSION_MANAGER.get_or_create(sessionId)
    name = Path(file.filename or "upload.tif")
    target = save_upload(file.file, f"{name.stem}{name.suffix or '.tif'}",
                         session=state.session_id, batch=batch)
    SESSION_MANAGER.set_image(state, target)
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    return {"ok": True, "config": config}


@router.post("/select_image_folder")
def api_select_image_folder(
    payload: SessionPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    folder = _native_picker("folder")
    if not folder:
        raise BadRequest("cancelled")
    folder_path = Path(folder).expanduser().resolve()
    if not folder_path.exists() or not folder_path.is_dir():
        raise BadRequest("not_a_directory")
    files = SESSION_MANAGER._list_directory_images(folder_path)
    if not files:
        raise NotFound("no_images")
    SESSION_MANAGER.set_image(state, files[0])
    config = SESSION_MANAGER.build_config(state, embed_image=False)
    return {"ok": True, "config": config}


@router.get("/image/{session_id}")
def api_image(session_id: str) -> Response:
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    if not state.encoded_image_bytes:
        raise NotFound("no_image")
    return Response(
        content=state.encoded_image_bytes,
        media_type=state.encoded_image_mime,
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/volume_slice/{session_id}")
def api_volume_slice(session_id: str, z: int = 0, axis: int = 0) -> Response:
    """Serve slice ``z`` along ``axis`` (0=Z,1=Y,2=X) as PNG (2.5D navigation)."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    png = SESSION_MANAGER.encode_slice_png(state, z, axis)
    if png is None:
        raise NotFound("not_a_volume")
    return Response(
        content=png,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/volume_slice_raw/{session_id}")
def api_volume_slice_raw(session_id: str, z: int = 0, axis: int = 0) -> Response:
    """Slice ``z`` along ``axis`` at full precision: uint16 little-endian,
    normalized to the volume's min..max (headers X-Shape "W,H", X-Value-Range)."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    out = SESSION_MANAGER.encode_slice_raw(state, z, axis)
    if out is None:
        raise NotFound("not_a_volume")
    body, headers = out
    return Response(content=body, media_type="application/octet-stream", headers=headers)


@router.get("/image_raw/{session_id}")
def api_image_raw(session_id: str) -> Response:
    """The 2D view's grayscale image at full precision (uint16, as above); 404
    for RGB images."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    out = SESSION_MANAGER.encode_image_raw(state)
    if out is None:
        raise NotFound("no_raw_image")
    body, headers = out
    return Response(content=body, media_type="application/octet-stream", headers=headers)


@router.post("/open_mask")
def api_open_mask(
    payload: OpenMaskPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    """Attach a label volume (from a file) to the current volume session."""
    try:
        SESSION_MANAGER.set_mask(state, Path(payload.path))
    except FileNotFoundError as exc:
        raise NotFound("file_not_found", detail=str(exc)) from exc
    except ValueError as exc:
        raise BadRequest("mask_mismatch", detail=str(exc)) from exc
    return {"ok": True}


@router.post("/auto_mask")
def api_auto_mask(
    payload: SessionPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    """Auto-detect + attach a ``*_masks`` / ``*_masks_edited`` / ``*_cp_masks``
    sibling of the current image (prefers the edited one). No dialog."""
    path = SESSION_MANAGER.try_auto_mask(state)
    return {"loaded": path is not None, "path": path}


@router.post("/select_mask_file")
def api_select_mask_file(
    payload: SessionPayload,
    state: SessionState = Depends(get_session_state),
) -> dict:
    """Native file picker (opened at the source image's folder) → attach the mask."""
    src_dir = str(state.current_path.parent) if state.current_path else None
    file_path = _native_picker("file", default_location=src_dir)
    if not file_path:
        raise BadRequest("cancelled")
    try:
        SESSION_MANAGER.set_mask(state, Path(file_path))
    except FileNotFoundError as exc:
        raise NotFound("file_not_found", detail=str(exc)) from exc
    except ValueError as exc:
        raise BadRequest("mask_mismatch", detail=str(exc)) from exc
    return {"ok": True}


@router.get("/sidecar_mask/{session_id}")
def api_sidecar_mask(session_id: str) -> dict:
    """A 2D image's ``*_masks`` sidecar as a segmentation payload: the cell
    labels (``mask``) as base64 uint32, so the page applies it as it would a
    segmentation."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    version = ""
    if state.current_path is not None and state.current_volume is None:   # before the labels are read:
        version = SESSION_MANAGER.mask_version(                           # a newer file is not seen yet
            state.current_path, state.current_image.shape[:2], read=True)
    arr = SESSION_MANAGER.sidecar_mask_2d(state)
    if arr is None:
        raise NotFound("no_mask")
    labels = np.ascontiguousarray(arr.astype(np.uint32, copy=False))
    h, w = labels.shape
    return {"mask": base64.b64encode(labels.tobytes()).decode("ascii"),
            "width": int(w), "height": int(h), "version": version}


@router.get("/mask_slice/{session_id}")
def api_mask_slice(session_id: str, z: int = 0, axis: int = 0, kind: str = "group",
                   skip_empty: bool = False) -> Response:
    """Raw bytes for mask slice ``z`` along ``axis``. ``kind='group'`` → ncolor
    group values (display); ``kind='instance'`` → identity labels. The header
    X-Mask-Empty says whether the slice has any label; with ``skip_empty`` the body
    of one without is left out."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    res = SESSION_MANAGER.mask_slice(state, z, axis, kind)
    if res is None:
        raise NotFound("no_mask")
    data, width, height, dtype = res
    empty = not np.frombuffer(data, np.uint8).any()
    if empty and skip_empty:
        data = b""
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "X-Mask-Width": str(width),
            "X-Mask-Height": str(height),
            "X-Mask-Dtype": dtype,
            "X-Mask-Empty": "1" if empty else "0",
            "Cache-Control": "no-cache",
        },
    )


@router.post("/mask_slice/{session_id}")
def api_put_mask_slice(session_id: str, request: Request, z: int = 0, axis: int = 0,
                       data: bytes = Depends(_raw_body), image: Optional[str] = None) -> dict:
    """Persist edited label bytes back into mask slice ``z`` along ``axis``."""
    with _editing(session_id, image) as state:
        SESSION_MANAGER.set_mask_slice(state, z, data, request.headers.get("X-Mask-Dtype", "uint32"), axis)
        return _edit_reply(state)


@router.get("/ncolor_map/{session_id}")
def api_ncolor_map(session_id: str) -> dict:
    """label → ncolor group (list indexed by label) for per-label 2D coloring, and whether
    there is something to undo or to redo."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    m = SESSION_MANAGER.ncolor_map(state)
    if m is None:
        raise NotFound("no_mask")
    return {"groups": m, **SESSION_MANAGER.edit_status(state)}


@router.post("/paint_sphere/{session_id}")
def api_paint_sphere(session_id: str, z: int = 0, axis: int = 0, group: int = 1, radius: int = 0,
                     label: int = -1, data: bytes = Depends(_raw_body), image: Optional[str] = None) -> dict:
    """Brush stroke → volume, in ncolor colour space. ``group`` is the selected
    colour; the stroke merges into adjacent same-colour cells (group 0 erases).
    ``label >= 0`` paints that cell label exactly instead (shuffled / sequential
    coloring; 0 erases). radius 0 = current slice, R = a true ball. Returns the
    affected label."""
    with _editing(session_id, image) as state:
        vol = state.current_volume
        if vol is None:
            raise BadRequest("no_volume")
        sshape = [vol.shape[a] for a in range(3) if a != (int(axis) % 3)]
        footprint = _pixels(data, "uint8", sshape).astype(bool)
        written = SESSION_MANAGER.paint_sphere(state, z, axis, group, radius, footprint,
                                               label=label if label >= 0 else None)
        return _edit_reply(state, label=written)


@router.post("/paint_balls/{session_id}")
def api_paint_balls(session_id: str, group: int = 1, radius: float = 1.0, snap: int = 0,
                    label: int = -1, body: dict = Depends(_json_body), image: Optional[str] = None) -> dict:
    """3D-view brush stroke (body: ``{"centers": [[x, y, z], ...]}`` in voxel-index
    coordinates): paint the swept union of balls of ``radius`` voxels with colour
    ``group``, merged into adjacent same-color cells (group 0 erases), or with
    cell ``label`` exactly when ``label >= 0``."""
    with _editing(session_id, image) as state:
        written = SESSION_MANAGER.paint_balls(state, body.get("centers"), radius, group, bool(snap),
                                              label=label if label >= 0 else None)
        return _edit_reply(state, label=written)


@router.post("/undo/{session_id}")
def api_undo(session_id: str, image: Optional[str] = None) -> dict:
    """Undo the last volume mask edit (server-owned history)."""
    with _editing(session_id, image) as state:
        changed = SESSION_MANAGER.undo(state)
        return _edit_reply(state, changed=changed)


@router.post("/redo/{session_id}")
def api_redo(session_id: str, image: Optional[str] = None) -> dict:
    """Redo the last undone volume mask edit (server-owned history)."""
    with _editing(session_id, image) as state:
        changed = SESSION_MANAGER.redo(state)
        return _edit_reply(state, changed=changed)


@router.get("/label_at/{session_id}")
def api_label_at(session_id: str, z: int = 0, axis: int = 0, y: int = 0, x: int = 0) -> dict:
    """3D colour picker: the (label, group) of the cell at a voxel."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    lab, grp = SESSION_MANAGER.label_at(state, z, axis, y, x)
    return {"label": lab, "group": grp}


@router.post("/fill_cell/{session_id}")
def api_fill_cell(session_id: str, z: int = 0, axis: int = 0, y: int = 0, x: int = 0,
                  group: int = -1, target: int = 0, erase: int = 0, image: Optional[str] = None) -> dict:
    """3D whole-cell fill: ``erase`` deletes the clicked cell; ``target>0`` merges
    it into that label (identity merge); else ``group`` recolours/colour-merges it.
    Returns the resulting label + history availability."""
    with _editing(session_id, image) as state:
        lab = SESSION_MANAGER.fill_cell(state, z, axis, y, x, group=group,
                                        target_label=target, erase=bool(erase))
        return _edit_reply(state, label=lab)


@router.get("/ncolor_volume/{session_id}")
def api_ncolor_volume(session_id: str, kind: str = "group", limit: int = 0) -> Response:
    """Raw label volume bytes (Z·Y·X order) for re-uploading the 3D label texture
    in place after an edit, which avoids a destroy/recreate flash. ``kind='group'``
    sends the ncolor groups (uint8), ``kind='instance'`` the cell labels in the
    smallest uint that holds them (dtype in X-Mask-Dtype). ``limit`` as in
    ``/volume_raw``."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    arr = SESSION_MANAGER.label_volume(state, kind, limit)
    if arr is None:
        raise NotFound("no_mask")
    nz, ny, nx = arr.shape
    return Response(content=arr.tobytes(), media_type="application/octet-stream",
                    headers={"X-Shape": f"{nx},{ny},{nz}", "X-Mask-Dtype": str(arr.dtype),
                             "Cache-Control": "no-cache"})


@router.post("/pick_ray/{session_id}")
def api_pick_ray(session_id: str, body: dict = Depends(_json_body)) -> dict:
    """3D pick: ray-march the label volume (body: ro, rd, boxMin, boxMax) and
    return the first labelled cell hit under the cursor."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    with _checking_values():
        lab, grp, vc = SESSION_MANAGER.pick_ray(
            state, body.get("ro"), body.get("rd"), body.get("boxMin"), body.get("boxMax"))
    return {"label": lab, "group": grp, "voxel": vc}


@router.post("/fill_ray/{session_id}")
def api_fill_ray(session_id: str, group: int = -1, target: int = 0, erase: int = 0,
                 body: dict = Depends(_json_body), image: Optional[str] = None) -> dict:
    """3D-view fill: ray-pick the cell (body: ro, rd, boxMin, boxMax) and fill its
    connected component (contiguous region only)."""
    with _editing(session_id, image) as state:
        lab = SESSION_MANAGER.fill_ray(state, body.get("ro"), body.get("rd"),
                                       body.get("boxMin"), body.get("boxMax"),
                                       group=group, target_label=target, erase=bool(erase))
        return _edit_reply(state, label=lab)


@router.post("/fill_label/{session_id}")
def api_fill_label(session_id: str, label: int = 0, group: int = -1,
                   target: int = 0, erase: int = 0, image: Optional[str] = None) -> dict:
    """Whole-cell op on a given label (used by the 3D picker/fill): erase deletes,
    target>0 identity-merges, else group recolours/colour-merges."""
    with _editing(session_id, image) as state:
        lab = SESSION_MANAGER.fill_label(state, label, group=group, target_label=target, erase=bool(erase))
        return _edit_reply(state, label=lab)


@router.post("/clear_mask/{session_id}")
def api_clear_mask(session_id: str, check: int = 0, image: Optional[str] = None) -> dict:
    """Remove every label of the volume. With ``check``, only say how many ``cells`` that
    would remove, and whether the undo history has room for them (``kept``): if not, they
    can be brought back only until the next edit."""
    with _editing(session_id, image) as state:
        if check:
            return {"ok": True, **SESSION_MANAGER.clear_check(state)}
        return _edit_reply(state, changed=SESSION_MANAGER.clear_mask(state))


@router.post("/save_mask/{session_id}")
def api_save_mask(session_id: str, pending: int = 0, image: Optional[str] = None) -> dict:
    """The Save button on the volume ``image``: write its mask to the *_edited sibling now
    and answer as ``save_labels`` does. With ``pending``, write only what the autosave has
    not written yet; an error says why it could not."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    with state.save_lock:                      # no other image can be opened until it is written
        _check_open(state, image)
        if pending:
            if not SESSION_MANAGER.flush_autosave(state):
                raise APIError("save_failed", detail=state.save_error)
            return {"ok": True}
        try:
            answer = SESSION_MANAGER.save_mask(state)
        except Exception as exc:
            raise APIError("save_failed", detail=state.save_error) from exc
    if answer is None:
        raise NotFound("no_mask", detail="this volume has no labels yet")
    return {"ok": True, **answer}


@router.post("/save_labels/{session_id}")
async def api_save_labels(session_id: str, request: Request, image: str = "",
                          base: Optional[str] = None) -> dict:
    """Write the cell labels of the 2D ``image`` (the page config's imagePath, empty for
    the sample) to a file beside it, see :meth:`SessionManager.save_labels`. The body is
    one little-endian uint32 per pixel, plain or as gzip. ``base`` is the version of the
    mask file that the page knows: one that was changed since is not replaced (409). An
    image that this browser has sent need not be open: the answer holds the file, which
    takes no more than the labels."""
    # (as when the page is loaded: a page can still save after a restart of the server)
    state = await run_in_threadpool(SESSION_MANAGER.get_or_create, session_id)
    path = state.current_path
    if state.current_volume is None and image == str(path or ""):
        shape, has_folder = state.current_image.shape[:2], path is not None and not is_upload(path)
    else:
        path, has_folder = Path(image), False
        shape = await run_in_threadpool(SESSION_MANAGER.upload_shape, session_id, image)
        if shape is None:
            raise ImageNotOpen(detail=_OTHER_IMAGE)
    size = 4 * shape[0] * shape[1]
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > size + size // 1000 + 1024:   # gzip adds a little to labels it cannot compress
            break
    if body.startswith(b"\x1f\x8b") and len(body) != size:
        try:
            body = zlib.decompressobj(wbits=31).decompress(body, size + 1)
        except zlib.error as exc:
            raise BadRequest("the labels arrived damaged") from exc
    if len(body) != size:
        raise BadRequest("the labels do not have the size of the image")
    labels = np.frombuffer(body, "<u4").reshape(shape)
    try:
        return {"ok": True, **await run_in_threadpool(
            SESSION_MANAGER.save_labels, state, path or Path("sample.tif"), labels, has_folder=has_folder,
            base=base)}
    except OSError as exc:
        raise APIError(exc.strerror or str(exc)) from exc


@router.get("/volume_bundle/{session_id}")
def api_volume_bundle(session_id: str) -> dict:
    """Intensity-only 3D bundle for the loaded volume (renders before masks)."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    bundle = SESSION_MANAGER.encode_volume_bundle(state)
    if bundle is None:
        raise NotFound("not_a_volume")
    return bundle


@router.get("/volume_histogram/{session_id}")
def api_volume_histogram(session_id: str) -> dict:
    """Histogram of the whole volume at full precision (65536 bins), so the display
    window can be set from exact percentiles of the entire stack."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    counts = SESSION_MANAGER.volume_histogram(state)
    if counts is None:
        raise NotFound("not_a_volume")
    # 65536 bins (16-bit) as little-endian uint32, base64: exact percentiles
    return {"bins": int(counts.size),
            "counts_b64": base64.b64encode(np.ascontiguousarray(counts, dtype="<u4").tobytes()).decode("ascii")}


@router.get("/volume_raw/{session_id}")
def api_volume_raw(session_id: str, kind: str = "group", limit: int = 0) -> Response:
    """Binary 3D volume for the WebGPU view: float16 intensity (normalized)
    followed by the label volume (ncolor groups, or the cell labels with
    ``kind='instance'``); layout in X-Shape / X-Image / X-Mask-Dtype. ``limit`` is the
    most voxels per axis the view's graphics device holds (0: any number): a longer
    axis keeps every k-th voxel, with the k of each axis in X-Step."""
    try:
        state = SESSION_MANAGER.get(session_id)
    except KeyError as exc:
        raise UnknownSession() from exc
    out = SESSION_MANAGER.encode_volume_raw(state, kind, limit)
    if out is None:
        raise NotFound("not_a_volume")
    body, headers = out
    return Response(content=body, media_type="application/octet-stream", headers=headers)


# The edits on a 2D image. ``key`` comes from the page config, so none of these needs a
# session: a page that was open while the server restarted can still save.


@router.get("/state/{key}")
def api_load_state(key: str) -> Response:
    """The last save as the page sent it, with its revision in X-Revision."""
    stored = STATE_STORE.load(key)
    if stored is None:
        raise NotFound("nothing is saved")
    revision, body = stored
    headers = {"X-Revision": str(revision), "Cache-Control": "no-store"}
    if body.startswith(b"\x1f\x8b"):   # gzip, which every browser undoes itself
        headers["Content-Encoding"] = "gzip"
    return Response(content=body, media_type="application/octet-stream", headers=headers)


@router.put("/state/{key}")
async def api_save_state(key: str, request: Request, base: int = Query(ge=0, le=2**53),
                         page: str = Query(max_length=16)) -> dict:
    """Store the body. ``base`` is the revision that the page started from and ``page`` tells
    the pages apart. 409, with the stored revision, if another page has saved since."""
    return {"ok": True, "revision": await STATE_STORE.save(key, request.stream(), base, page)}


@router.delete("/state/{key}")
def api_delete_state(key: str) -> dict:
    STATE_STORE.delete(key)
    return {"ok": True}
