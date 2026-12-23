"""Generic in-kernel tile server for zoomable, GPU-colormapped linked viewers.

A ``TileSource`` is an in-memory set of named layer *pyramids* (built once via
:mod:`ocdkit.plot.pyramid`) plus opaque named *attachments* (vector overlays,
per-object geometry, panel data — whatever a host wants to stream to its viewer)
and an ``info_extra`` dict merged into ``/info``. The server is a lazy daemon
thread (no separate process); it exposes the GENERIC routes — ``/info``,
``/tile``, ``/attach`` — and a ``register_extension`` hook so a host application
mounts its own routes (the viewer HTML, domain endpoints) on the same app.

Nothing here knows what the layers, labels, grid, or attachments *mean* — that's
the host's job — so the same engine composes into any application.

A host's source stays until the host calls :func:`drop`. The sources that ocdkit
makes for its own figures share one memory limit (``OCDKIT_TILESERVE_MAX_MB``), and
the ones used longest ago are dropped when they go over it (see ``_make_room``).
"""
from __future__ import annotations

import gzip
import itertools
import os
import threading
import uuid
from functools import cache, cached_property

import numpy as np

from ._layers import as_layer, plain_values
from ._ports import listening_socket
from ._pyramid import image_pyramid, pyramid_dims


# ─────────────────────────────── source ─────────────────────────────────

class _Attachment(tuple):
    """``(blob bytes, extra response headers, media type)`` and, once a page asked
    for it, the compressed blob."""

    # Raw label/instance matrices (uint16/int32) are the bulk of mask-tile bytes but
    # gzip ~30x (long runs of one id); float image tiles barely compress (~1.3x), and
    # gzipping a 32 MB tile to save nothing wastes ~0.5s. So a cheap 256 KiB probe
    # decides per tile, and the verdict is cached so retries don't recompress. This is
    # what keeps masks fast over a remote / forwarded link (e.g. VS Code Remote-SSH
    # port forward, ~30 MB/s) where the raw matrices would otherwise crawl.
    @cached_property
    def gzipped(self) -> bytes | None:
        """The compressed blob, or None when compressing saves too little."""
        blob = self[0]
        sample = blob[:262144]
        if len(gzip.compress(sample, 1)) > 0.7 * len(sample):
            return None                     # a float image tile: send it raw
        gz = gzip.compress(blob, 1)
        return gz if len(gz) < 0.9 * len(blob) else None

    @property
    def nbytes(self) -> int:
        return len(self[0]) + len(self.__dict__.get("gzipped") or b"")


class TileSource:
    """In-memory, per-source set of layer pyramids + opaque attachments.

    ``layers`` maps a label to a full-res 2D array ((H, W) intensity that the
    client colormaps on the GPU, or (H, W, 3|4) RGB(A)). Level dims are
    deterministic from (H, W), so a viewer can lay out + pick levels before any
    data has filled in (data arrives asynchronously via :func:`fill`).
    """

    def __init__(self, width: int, height: int, n_levels: int = 5):
        self.width = int(width)
        self.height = int(height)
        self.n_levels = n_levels
        self._dims = pyramid_dims(self.height, self.width, n_levels)
        self._declared: list[str] = []
        # Layers stored WITHOUT a pyramid (a single full-res level): label masks
        # that swap in only at full res, big overlays, etc. — the host opts a
        # layer in via ``single_level=`` at register time or ``meta['pyramid']``.
        self._single: set[str] = set()
        self._pyr: dict[str, list] = {}
        # Whether float16 is too coarse for an intensity layer (see _layers.as_layer).
        self.exact: dict[str, bool] = {}
        # Per-layer display meta the client uses to colormap/normalize on the
        # GPU: {"mode": "intensity"|"rgb", "lo": float, "hi": float, ...}.
        self.meta: dict[str, dict] = {}
        # Optional 2D LAYOUT: list[list[str|None]] (visual rows x cols; None =
        # blank). When set, the viewer arranges cells by this grid; labels index
        # meta/the pyramids exactly like flat layers.
        self.grid: list | None = None
        # Opaque named attachments the host streams to its viewer: name ->
        # (blob bytes, extra response headers, media type). Served by /attach.
        # 204 until present, so the viewer can retry while they build.
        self.attachments: dict[str, _Attachment] = {}
        # Extra fields merged into /info (e.g. host panel-axis geometry).
        self.info_extra: dict = {}
        # label -> producer() of a deferred layer (see register_lazy).
        self.lazy: dict = {}
        # A figure's own source: may be dropped to stay under the memory limit, the
        # one with the lowest ``used`` number first (see _make_room).
        self.evictable = False
        self.used = next(_USES)
        self.content_key: str | None = None        # its key in _CONTENT_SIDS, if any

    def declare(self, label: str, single_level: bool = False):
        if label not in self._declared:
            self._declared.append(label)
        if single_level:
            self._single.add(label)

    def add_layer(self, label: str, arr: np.ndarray, meta: dict | None = None):
        """Add a layer from any numeric array. ``meta`` holds its display settings, and
        what is missing comes from the array (see :func:`._layers.as_layer`)."""
        try:
            arr, meta, exact = as_layer(arr, meta, self.width, self.height)
        except ValueError as e:
            raise ValueError(f"layer {label!r}: {e}") from None
        self.declare(label)
        # A layer may opt OUT of the pyramid (build only the full-res level).
        # ``meta['pyramid'] is False`` triggers it too, for hosts that decide at
        # fill time — though ``single_level=`` at register time is preferred so
        # /info reports a single level from the start.
        if meta.get("pyramid") is False:
            self._single.add(label)
        # label-like layers set meta['downsample']='nearest' so coarse levels
        # keep exact values instead of blending across edges.
        _ds = meta.get("downsample", "mean")
        _nl = 1 if label in self._single else self.n_levels
        self.meta[label], self.exact[label] = meta, exact
        self._pyr[label] = image_pyramid(arr, _nl, mode=_ds)

    def attach(self, name: str, blob: bytes, headers: dict | None = None,
               media: str = "application/octet-stream"):
        self.attachments[name] = _Attachment((blob, dict(headers or {}), media))

    @property
    def nbytes(self) -> int:
        """Bytes held by the layers and the attachments."""
        return (sum(arr.nbytes for pyr in list(self._pyr.values()) for _, _, arr in pyr)
                + sum(a.nbytes for a in list(self.attachments.values())))

    def ready(self, label: str) -> bool:
        return label in self._pyr

    def layers(self) -> list[str]:
        return list(self._declared)

    def level_dims(self, label: str):
        if label in self._single:
            return [[self.height, self.width]]    # single full-res level (no pyramid)
        return [list(d) for d in self._dims]      # same for every multi-level layer (FOV)

    def n_level(self, label: str) -> int:
        return 1 if label in self._single else len(self._dims)

    def level(self, label: str, level: int):
        """Return ``(lh, lw, ndarray)`` for a level, or None if not filled."""
        pyr = self._pyr.get(label)
        if not pyr:
            return None
        level = max(0, min(int(level), len(pyr) - 1))
        return pyr[level]

    def pick_level(self, label: str, target_w: int, target_h: int) -> int:
        """Index of the COARSEST pyramid level whose dims cover
        ``(target_w, target_h)`` — the finest level if none does.

        Levels are indexed coarse(0) → fine. A headless consumer rendering to a
        fixed-size raster should render *down* from the coarsest covering tier
        rather than grabbing the coarse default (level 0), which would be blocky,
        or always the finest, which wastes work."""
        dims = self.level_dims(label)              # [[h, w], ...] coarse → fine
        li = self.n_level(label) - 1
        for j, (lh, lw) in enumerate(dims):
            if lw >= target_w and lh >= target_h:
                li = j
                break
        return li


# ───────────────────────────── registry ─────────────────────────────────

_SOURCES: dict[str, TileSource] = {}
_LOCK = threading.Lock()
_USES = itertools.count()                # numbers every use of a source, in order
_LAST_REQUESTED: str | None = None       # the figure source a page asked for last


def _add_source(src: TileSource) -> str:
    sid = uuid.uuid4().hex[:12]
    with _LOCK:
        _SOURCES[sid] = src
        if src.content_key is not None:
            _CONTENT_SIDS[src.content_key] = sid
    return sid


def _remove_source(sid: str):
    """Forget a source and its content key. Call with ``_LOCK`` held."""
    src = _SOURCES.pop(sid, None)
    if src is not None and _CONTENT_SIDS.get(src.content_key) == sid:
        del _CONTENT_SIDS[src.content_key]


def _requested(sid: str) -> "TileSource | None":
    """The source a page asks for, marked as used."""
    global _LAST_REQUESTED
    src = _SOURCES.get(sid)
    if src is not None:
        src.used = next(_USES)
        if src.evictable:
            _LAST_REQUESTED = sid
    return src


@cache
def _system_memory() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):        # Windows has no sysconf
        from ..viewer.system import _read_meminfo
        return _read_meminfo()[0] or float("inf")


def _max_bytes() -> float:
    """The memory that figure sources may hold together: ``OCDKIT_TILESERVE_MAX_MB``
    ("inf" for no limit), or 2 GB or a quarter of the system memory, whichever is
    smaller."""
    try:
        return float(os.environ["OCDKIT_TILESERVE_MAX_MB"]) * 2**20
    except (KeyError, ValueError):
        return min(2 * 2**30, _system_memory() / 4)


def _make_room(sid: str):
    """Bring the figure sources back under the memory limit after ``sid`` grew.

    Without this, every redraw of a figure keeps another full copy of its images
    until the kernel stops. Drops the figure sources used longest ago, but never the
    one being written or the one a page asked for last, even if those alone are over
    the limit. The sources of other programs are neither counted nor dropped: open
    viewers depend on them.
    """
    limit = _max_bytes()
    with _LOCK:
        src = _SOURCES.get(sid)
        if src is None or not src.evictable:
            return
        src.used = next(_USES)
        held = {i: s.nbytes for i, s in _SOURCES.items() if s.evictable}
        excess = sum(held.values()) - limit
        for i in sorted(held, key=lambda i: _SOURCES[i].used):
            if not excess > 0:
                break
            if held[i] and i not in (sid, _LAST_REQUESTED):
                _remove_source(i)
                excess -= held[i]


# ── out-of-process mode (flag-gated; default None = in-process) ──────────────
# With OCDKIT_TILESERVE_OOP set, ensure_server() spawns a child process
# (tileserve/_proc.py) running the FastAPI app off the kernel's GIL and sets
# _OOP_CLIENT; the population fns below then RPC the child instead of mutating
# the kernel's _SOURCES. _OOP_KNOWN tracks sids the kernel registered so a
# kernel-side existence check (get_source(sid) is None) still works.
_OOP_CLIENT = None
_OOP_KNOWN: set = set()


class _OOPSourceProxy:
    """Truthy stand-in get_source() returns in OOP mode for a known sid (the real
    source lives in the child). Existence checks pass; ATTRIBUTE access raises on
    purpose until Phase 1b adds RPC accessors (hosts that read/mutate a source
    kernel-side must be ported)."""
    __slots__ = ("sid",)

    def __init__(self, sid):
        self.sid = sid

    def __getattr__(self, k):
        raise RuntimeError(
            f"get_source({self.sid!r}).{k}: kernel-side source attribute access is "
            "not supported in OOP mode yet (needs Phase 1b RPC accessors)")


def register(width: int, height: int, layers: dict[str, np.ndarray],
             n_levels: int = 5, single_level=None) -> str:
    """Register a source's full-res layers (handed in as ready arrays).

    An array of any numeric type works: (H, W) is drawn as intensity over the range of
    its values, and (H, W, 3|4) as color. Use :func:`fill` to set the limits instead.
    ``single_level`` is an optional collection of labels stored WITHOUT a
    pyramid (one full-res level) — e.g. label masks that need no coarse levels.
    """
    if _OOP_CLIENT is not None:
        sid = _OOP_CLIENT.call('register', (width, height, layers),
                               {'n_levels': n_levels, 'single_level': single_level})
        _OOP_KNOWN.add(sid)
        return sid
    src = TileSource(width, height, n_levels=n_levels)
    src._single |= set(single_level or ())      # mark before add_layer (sets level count)
    for label, arr in layers.items():
        if arr is not None:
            src.add_layer(label, arr)
    return _add_source(src)


def register_pending(width: int, height: int, labels, n_levels: int = 5,
                     grid=None, single_level=None, evictable: bool = False) -> str:
    """Declare a source's layers (dims known) with NO data yet; returns sid.

    The viewer can lay out + request tiles immediately; data fills in
    asynchronously via :func:`fill`. ``grid`` is the optional 2D tile layout.
    ``single_level`` is an optional collection of labels stored WITHOUT a
    pyramid (one full-res level) — /info reports a single level for them, so the
    viewer never requests a coarse tile that doesn't exist. ``evictable`` marks the
    source of a figure that still shows something when its data is dropped to stay
    under the memory limit (see :func:`_make_room`).
    """
    if _OOP_CLIENT is not None:
        sid = _OOP_CLIENT.call('register_pending', (width, height, labels),
                               {'n_levels': n_levels, 'grid': grid, 'single_level': single_level,
                                'evictable': evictable})
        _OOP_KNOWN.add(sid)
        return sid
    src = TileSource(width, height, n_levels=n_levels)
    _single = set(single_level or ())
    for label in labels:
        src.declare(label, single_level=(label in _single))
    src.grid = grid
    src.evictable = evictable
    return _add_source(src)


def fill(sid: str, label: str, arr: np.ndarray, meta: dict | None = None):
    """Attach a projected layer to a pending source (background thread). ``meta`` holds
    the display settings, such as ``mode`` ("intensity" or "rgb"), ``lo``, and ``hi``."""
    if _OOP_CLIENT is not None:
        return _OOP_CLIENT.call('fill', (sid, label, arr), {'meta': meta})
    src = _SOURCES.get(sid)
    if src is not None and arr is not None:
        src.add_layer(label, arr, meta)
        _make_room(sid)


def register_lazy(sid: str, label: str, producer):
    """Register a deferred producer for ``label``; ``producer()`` returns
    ``(arr, meta)`` and runs on the FIRST request for that tile."""
    if _OOP_CLIENT is not None:
        arr, meta = producer()          # eager: the producer needs live kernel objects
        return fill(sid, label, arr, meta)
    src = _SOURCES.get(sid)
    if src is not None:
        src.lazy[label] = producer


# Content-addressed registration: identical arrays with identical settings map to
# ONE source, so callers never need their own per-object cache and can't serve a
# stale tile (different content → different hash → different sid).
_CONTENT_SIDS: dict[str, str] = {}


def _reuse(key: str) -> "str | None":
    """The source that holds this content, marked as used, or None."""
    with _LOCK:
        sid = _CONTENT_SIDS.get(key)
        if sid is not None:
            _SOURCES[sid].used = next(_USES)
        return sid


def register_array(arr: np.ndarray, *, meta: dict | None = None,
                   label: str = "scalar", single_level: bool = True,
                   n_levels: int = 1) -> tuple[str, str]:
    """Register a single ready array as a tile source, deduplicated by content.

    Returns ``(sid, label)``. Build the raw-tile URL as
    ``f"{ensure_server()}/tile/{sid}/{label}/99?fmt=raw"``, with a label that is
    not a plain word quoted by :func:`urllib.parse.quote`. The values of a 2D array
    come as float16, or as float32 where that is too coarse: see the ``X-Dtype``
    header. Repeated calls with identical arguments reuse the same source (no
    re-fill, stable URL = browser-cache friendly); changed content or settings
    register a fresh source automatically.
    """
    if _OOP_CLIENT is not None:         # the child keeps the content keys
        sid, label = _OOP_CLIENT.call('register_array', (arr,), {
            'meta': meta, 'label': label, 'single_level': single_level, 'n_levels': n_levels})
        _OOP_KNOWN.add(sid)
        return sid, label
    import hashlib
    a, meta = np.ascontiguousarray(arr), plain_values(meta)
    digest = hashlib.blake2b(a, digest_size=16)
    # Equal bytes can be another picture: zeros of another shape, or the same array
    # between other limits.
    digest.update(repr((a.shape, a.dtype.str, sorted(meta.items()), label,
                        single_level, n_levels)).encode())
    key = digest.hexdigest()
    sid = _reuse(key)
    if sid is not None:
        return sid, label
    h, w = (*a.shape, 1)[:2]
    src = TileSource(w, h, n_levels=n_levels)
    src.declare(label, single_level=single_level)
    # A copy: when the caller changes its array in place, the key no longer fits it.
    src.add_layer(label, a.copy(), meta)
    src.evictable, src.content_key = True, key
    sid = _add_source(src)
    _make_room(sid)
    return sid, label


def attach(sid: str, name: str, blob: bytes, headers: dict | None = None,
           media: str = "application/octet-stream"):
    """Attach an opaque named blob to a source, served by ``/attach/{sid}/{name}``."""
    if _OOP_CLIENT is not None:
        return _OOP_CLIENT.call('attach', (sid, name, blob), {'headers': headers, 'media': media})
    src = _SOURCES.get(sid)
    if src is not None:
        src.attach(name, blob, headers, media)
        _make_room(sid)


def register_blob(name: str, blob: bytes, headers: dict | None = None,
                  media: str = "application/octet-stream") -> str:
    """Host one encoded picture as a source of its own, served by
    ``/attach/{sid}/{name}``, and return the sid. Like :func:`register_array`, the same
    content gives the same source, and it may be dropped to stay under the memory limit."""
    if _OOP_CLIENT is not None:         # the child keeps the content keys
        sid = _OOP_CLIENT.call('register_blob', (name, blob), {'headers': headers, 'media': media})
        _OOP_KNOWN.add(sid)
        return sid
    import hashlib
    digest = hashlib.blake2b(blob, digest_size=16)
    digest.update(repr((name, media, sorted((headers or {}).items()))).encode())
    key = digest.hexdigest()
    sid = _reuse(key)
    if sid is not None:
        return sid
    src = TileSource(1, 1)
    src.declare("_hosted")
    src.attach(name, blob, headers, media)
    src.evictable, src.content_key = True, key
    sid = _add_source(src)
    _make_room(sid)
    return sid


def get_source(sid: str) -> "TileSource | None":
    if _OOP_CLIENT is not None:
        return _OOPSourceProxy(sid) if sid in _OOP_KNOWN else None
    return _SOURCES.get(sid)


def drop(sid: str):
    """Forget a source and free everything it holds."""
    if _OOP_CLIENT is not None:
        _OOP_KNOWN.discard(sid)
        _OOP_CLIENT.call('drop', (sid,))
        return
    with _LOCK:
        _remove_source(sid)


def set_info_extra(sid: str, key: str, value):
    """Set one ``info_extra`` field on a source (merged into /info). A host uses
    this instead of ``get_source(sid).info_extra[key] = value`` so it works in OOP
    mode, where the source lives in the child."""
    if _OOP_CLIENT is not None:
        return _OOP_CLIENT.call('set_info_extra', (sid, key, value))
    src = _SOURCES.get(sid)
    if src is not None:
        src.info_extra[key] = value


def get_info_extra(sid: str) -> dict:
    """Return a COPY of a source's ``info_extra`` (empty if unknown). Use instead of
    reading ``get_source(sid).info_extra`` so it works in OOP mode."""
    if _OOP_CLIENT is not None:
        return _OOP_CLIENT.call('get_info_extra', (sid,))
    src = _SOURCES.get(sid)
    return dict(src.info_extra) if src is not None else {}


def is_oop() -> bool:
    """True when the server runs out-of-process — a host's own population fns should
    then route through :func:`oop_call` instead of mutating kernel state."""
    return _OOP_CLIENT is not None


def oop_call(name: str, args=(), kwargs=None):
    """Route a registered command (see :func:`_register_dispatch`) to the OOP child."""
    return _OOP_CLIENT.call(name, args, kwargs)


# Command dispatch map for the out-of-process server (``tileserve/_proc.py``):
# command name -> in-process implementation, used by the OOP child's control loop
# to apply pushed commands to its own stores. ocdkit registers its own population
# fns here; host packages add theirs via ``_register_dispatch`` (e.g. a host app's
# spectra registration). UNUSED by the default in-process path.
_DISPATCH: dict = {}


def _register_dispatch(fn):
    """Expose ``fn`` to the OOP child's control loop under its name (``fn.__name__``)."""
    _DISPATCH[fn.__name__] = fn
    return fn


for _f in (register, register_pending, fill, register_array, register_blob, attach, drop,
          set_info_extra, get_info_extra):
    _DISPATCH[_f.__name__] = _f


def _encode_level(lh: int, lw: int, arr: np.ndarray, fmt: str):
    """Encode a level array to bytes + media type for the wire.

    ``fmt='raw'`` → little-endian raw bytes (uint8 RGBA / float32) the client
    uploads straight to a GPU texture. ``fmt='jxl'`` / ``'png'`` → compressed.
    """
    a = np.ascontiguousarray(arr)
    if fmt == "raw":
        return a.tobytes(), "application/octet-stream"
    if fmt == "jxl":
        try:
            from ..plot.svg import _jxl_bytes  # type: ignore
        except Exception:
            _jxl_bytes = None
        if _jxl_bytes is not None:
            return _jxl_bytes(a), "image/jxl"
    from ..plot.svg import encode_png
    if a.dtype != np.uint8:
        a = (np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)
    return encode_png(a), "image/png"


# ──────────────────────── host extension hooks ──────────────────────────

_EXTENSIONS: list = []     # fn(app) -> mounts host routes on the FastAPI app
_RESET_HOOKS: list = []    # fn() -> clears host-side per-source state on reset


def register_extension(fn):
    """Register ``fn(app)`` to mount host routes (viewer HTML, domain endpoints)
    on the server's FastAPI app. Call before :func:`ensure_server`."""
    _EXTENSIONS.append(fn)


def register_reset_hook(fn):
    """Register ``fn()`` invoked by :func:`reset_server` to clear host state."""
    _RESET_HOOKS.append(fn)


# ─────────────────────── lazy in-kernel server ──────────────────────────

_SERVER = None
_SERVER_LOCK = threading.Lock()


def make_app():
    """Build the FastAPI app with the generic routes + host extensions."""
    from fastapi import FastAPI, Header
    from fastapi.responses import JSONResponse, Response
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="ocdkit tileserve")
    # Figures display from a different origin than this localhost-only server and
    # fetch tile bytes cross-origin — allow it (no security boundary to protect).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                       allow_headers=["*"], expose_headers=["*"])
    # Tells a page to stop asking and to say that the cell has to run again: the
    # source was dropped, or belongs to a kernel that is gone. The Jupyter proxy
    # sends the same header when no server answers.
    gone = {"X-Tileserve-Gone": "1", "Cache-Control": "no-store"}

    @app.get("/info/{sid}")
    async def info(sid: str):
        src = _requested(sid)
        if src is None:
            return JSONResponse({"error": "unknown source"}, status_code=404, headers=gone)
        out = {
            "width": src.width, "height": src.height,
            "layers": {lbl: src.level_dims(lbl) for lbl in src.layers()},
            "meta": {lbl: src.meta.get(lbl, {"mode": "rgb"}) for lbl in src.layers()},
            "grid": src.grid,
        }
        out.update(src.info_extra)
        return JSONResponse(out)

    @app.get("/layout/{sid}")
    async def layout(sid: str, w: float = 1000.0, label_pos: str = "top_middle"):
        """Width-driven figure geometry (cell rects, panel box, canvas/full
        height) for container width ``w`` — the single source of truth shared by
        the browser viewer and the headless compositor (see :mod:`.layout`)."""
        src = _requested(sid)
        if src is None:
            return JSONResponse({"error": "unknown source"}, status_code=404, headers=gone)
        from .layout import compute_layout
        ie = getattr(src, "info_extra", {}) or {}
        panel_axes = ie.get("panel_axes") or ie.get("spectra_axes")
        layers = {lbl: None for lbl in src.layers()}
        return JSONResponse(compute_layout(src.grid, layers, panel_axes, w,
                                           label_pos=label_pos,
                                           cell_aspect=src.height / max(1, src.width)))

    @app.get("/tile/{sid}/{label:path}/{level}")
    async def tile(sid: str, label: str, level: int, fmt: str = "raw", f32: int = 0,
                   crop: str = "", rgbf16: int = 0):
        src = _requested(sid)
        if src is None:
            return JSONResponse({"error": "unknown source"}, status_code=404, headers=gone)
        lv = src.level(label, level)
        if lv is None:
            # declared but not filled → 204 (retry); unknown layer → 404.
            if label in src.layers():
                producer = src.lazy.pop(label, None)     # taken out, so it runs once
                if producer is not None:
                    def _run():
                        try:
                            fill(sid, label, *producer())
                        except Exception as _e:
                            print("[tileserve lazy]", label, _e)
                    threading.Thread(target=_run, daemon=True,
                                     name=f"lazy-{label}").start()
                return Response(status_code=204, headers={"Cache-Control": "no-store"})
            return JSONResponse({"error": f"no layer {label}"}, status_code=404)
        lh, lw, arr = lv
        m = src.meta.get(label, {"mode": "rgb"})
        # ?crop=x0,y0,x1,y1 (FOV-norm [0,1]) → serve ONLY that sub-rect of the level,
        # snapped to pixel edges. Lets a zoomed-in / snapped view fetch just the
        # region in frame at full res instead of the whole-FOV tile. The actual
        # served rect (after snapping + clamping) rides back in X-Crop so the client
        # can place it; absent/invalid crop = the full level (unchanged behaviour).
        croprect = "0,0,1,1"
        if crop:
            try:
                cx0, cy0, cx1, cy1 = (float(v) for v in crop.split(","))
                px0 = max(0, min(lw, int(round(cx0 * lw)))); px1 = max(0, min(lw, int(round(cx1 * lw))))
                py0 = max(0, min(lh, int(round(cy0 * lh)))); py1 = max(0, min(lh, int(round(cy1 * lh))))
                if px1 <= px0: px1 = min(lw, px0 + 1)
                if py1 <= py0: py1 = min(lh, py0 + 1)
                arr = arr[py0:py1, px0:px1]
                croprect = f"{px0/lw:.6f},{py0/lh:.6f},{px1/lw:.6f},{py1/lh:.6f}"
            except Exception:
                croprect = "0,0,1,1"
        # float16 wire for scalar INTENSITY tiles: halves the transfer (the GPU
        # samples R16F as float, so the shader is unchanged). Display error is
        # ~0.01% of the value range and lo/hi ride exact in the headers, so the
        # global-pool normalization is unaffected. raw fmt only; ?f32=1 opts out.
        if (fmt == "raw" and m.get("mode") == "intensity" and arr.ndim == 2
                and arr.dtype == np.float32 and not f32 and not src.exact.get(label)):
            # clip to the float16 range first — raw 16-bit intensity reaches 65535
            # but float16 maxes at 65504, so the top ~31 codes would overflow to
            # inf. Clamping costs ≤0.05% only at the absolute peak (lo/hi exact).
            arr = np.clip(arr, -65504.0, 65504.0).astype("<f2")
        # float16 RGBA wire for FLOAT RGB tiles (opt-in via ?rgbf16=1 — sent by the
        # WebGPU/HDR client). Packs 3->4 (opaque alpha) and casts to <f2 so the
        # client uploads the raw bytes straight to an rgba16float texture (the GPU
        # reads them as half). This removes the client-side per-pixel float->half
        # conversion loop, which was a ~30ms frame hitch each time a zoom crossed
        # an RGB pyramid level. Other clients omit the flag → float32 (unchanged).
        elif (fmt == "raw" and rgbf16 and arr.ndim == 3
                and arr.dtype == np.float32):
            if arr.shape[2] == 3:
                arr = np.concatenate(
                    [arr, np.ones((arr.shape[0], arr.shape[1], 1), arr.dtype)], axis=2)
            arr = np.clip(arr, -65504.0, 65504.0).astype("<f2")
        sh, sw = arr.shape[0], arr.shape[1]          # SERVED dims (cropped if cropping)
        body, media = _encode_level(sh, sw, arr, fmt)
        ch = 1 if arr.ndim == 2 else arr.shape[2]
        return Response(content=body, media_type=media, headers={
            "X-Level-Width": str(sw), "X-Level-Height": str(sh),
            "X-Crop": croprect,                       # FOV-norm rect this tile covers
            "X-Level": str(max(0, min(level, src.n_level(label) - 1))),
            "X-Channels": str(ch), "X-Dtype": str(arr.dtype),
            "X-Mode": str(m.get("mode", "rgb")),
            "X-Lo": repr(float(m.get("lo", 0.0))),
            "X-Hi": repr(float(m.get("hi", 1.0))),
            "X-Kind": str(m.get("kind", "reduction")),
            "X-Bitmax": repr(float(m.get("bit_max", 1.0))),
            "X-Downsample": str(m.get("downsample", "mean")),
            # a (sid, label, level, fmt) tile is IMMUTABLE once filled (sid is a
            # fresh uuid per run) → let the browser cache it, so re-zooming /
            # snapping back to a visited region is instant (no refetch). The 204
            # "not filled yet" path stays no-store so it keeps retrying.
            "Cache-Control": "private, max-age=86400, immutable",
        })

    @app.get("/attach/{sid}/{name:path}")
    async def attach_get(sid: str, name: str, accept_encoding: str = Header(None)):
        src = _requested(sid)
        if src is None:                             # 204, because figure pages read a 4xx body as an image
            return Response(status_code=204, headers=gone)
        a = src.attachments.get(name)
        if a is None:
            return Response(status_code=204)        # not ready / none — retry
        blob, headers, media = a
        h = {"Cache-Control": "no-store"}
        h.update(headers or {})
        # gzip compressible tiles (mask matrices ~30x) on a slow/forwarded link;
        # the probe skips incompressible float image tiles (they'd just waste CPU).
        if (len(blob) > 65536 and "Content-Encoding" not in h
                and "gzip" in (accept_encoding or "")):
            gz = a.gzipped
            if gz is not None:
                _make_room(sid)                     # the compressed copy is kept too
                h["Content-Encoding"] = "gzip"
                return Response(content=gz, media_type=media, headers=h)
        return Response(content=blob, media_type=media, headers=h)

    @app.get("/encode/{sid}/{name}")
    async def encode_get(sid: str, name: str, fmt: str = "png"):
        """Re-encode a RAW-float16 tile attachment (8-byte ``<II`` header +
        w*h*4 float16 RGBA linear-P3, as ``image_grid`` attaches HDR cells) to a
        downloadable image: ``fmt=png`` (SDR), ``uhdr``/``jpg`` (Ultra-HDR JPEG),
        or ``jxl`` (lossless P3+PQ JPEG-XL). Serves the workbench zoom modal's
        Save picker, which can't call opencodecs from the browser. Non-raw
        (already-encoded) attachments → 415; missing → 204 (retry)."""
        import struct as _struct
        src = _requested(sid)
        if src is None:
            return Response(status_code=204, headers=gone)
        a = src.attachments.get(name)
        if a is None:
            return Response(status_code=204)
        blob, _headers, media = a
        try:
            if media != "application/octet-stream" or len(blob) < 8:
                raise ValueError("not raw")
            w, h = _struct.unpack_from("<II", blob, 0)
            if len(blob) != 8 + w * h * 4 * 2:
                raise ValueError("not a raw-f16 RGBA tile")
            rgba = np.frombuffer(blob, dtype="<f2", offset=8).reshape(h, w, 4)
            rgb = np.ascontiguousarray(rgba[:, :, :3].astype(np.float32))
        except Exception:
            return Response(status_code=415)   # not a re-encodable raw tile
        from ..io.figure_server import ArraySource
        _fmt = {"jpg": "uhdr", "jpeg": "uhdr", "uhdr": "uhdr",
                "jxl": "jxl", "jxl-hdr-pq": "jxl"}.get(fmt, "png")
        enc = ArraySource(rgb, fmt=_fmt)
        try:
            out = enc.get_bytes()
        except Exception as e:                          # noqa: BLE001
            return Response(status_code=500, content=str(e)[:200])
        return Response(content=out, media_type=enc.content_type,
                        headers={"Cache-Control": "no-store"})

    # ── generic viewer HTML (the zoomable colormap tile grid + LinkedPanel) ──
    from fastapi.responses import HTMLResponse
    from .viewer import GONE_HTML, grid_html

    @app.get("/grid/{sid}", response_class=HTMLResponse)
    async def grid(sid: str, panel: str = "spectra", hdr_gain: str = "auto",
                   hdr_cmap: str = "", ref_re: str = ""):
        # panel: which LinkedPanel the bottom box hosts ("spectra" density lines
        # or "scatter" discrete object points). hdr_gain: "auto" tracks the display
        # headroom, a number forces the HDR multiplier. hdr_cmap: a colormap name
        # lifts intensity tiles through the HDR pipeline. ref_re: optional host
        # regex (token chars only) that lights up matching reference overlays.
        if _requested(sid) is None:
            return HTMLResponse(GONE_HTML, status_code=404, headers=gone)
        return grid_html(sid, panel=panel, hdr_cmap=hdr_cmap, hdr_gain=hdr_gain,
                         ref_token_re=ref_re)

    for ext in _EXTENSIONS:
        try:
            ext(app)
        except Exception as e:                       # noqa: BLE001
            print("[tileserve] extension:", e)
    return app


def start_server():
    """Serve the app on a daemon thread; return ``(server, thread, port)``.

    Returns when the server accepts requests: a cold first uvicorn import can take
    seconds, and pages fetch immediately.
    """
    import time
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(make_app(), log_level="warning"))
    sock = listening_socket()
    port = sock.getsockname()[1]
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True,
                              name="ocdkit-tileserve")
    thread.start()
    deadline = time.time() + 20.0
    while not server.started and time.time() < deadline:
        if not thread.is_alive():
            sock.close()
            raise RuntimeError("the tile server stopped while starting")
        time.sleep(0.01)
    return server, thread, port


def ensure_server() -> str:
    """Lazily start the server on a daemon thread; return its base URL.

    Started once and reused for the life of the kernel, always on the same few ports
    of this user (see :mod:`._ports`).
    """
    global _SERVER, _OOP_CLIENT
    with _SERVER_LOCK:
        if _SERVER is not None:
            return _SERVER["url"]
        if os.environ.get("OCDKIT_TILESERVE_OOP"):
            from . import _proc
            _exts = sorted({getattr(fn, "__module__", "") for fn in _EXTENSIONS} - {""})
            try:
                _OOP_CLIENT = _proc.spawn(_exts)
                _url = _public_url(_OOP_CLIENT.port, _OOP_CLIENT.url)
                _SERVER = {"oop": _OOP_CLIENT, "url": _url, "local_url": _OOP_CLIENT.url}
                _install_transport(_OOP_CLIENT.url)
                return _url
            except Exception as _e:                  # child won't start → don't break figures
                import warnings
                warnings.warn(
                    f"tileserve out-of-process child failed to start ({_e!r}); "
                    "falling back to the in-process server", RuntimeWarning)
                _OOP_CLIENT = None                   # population fns route in-process again
        import sys

        # The server runs in a daemon THREAD of this (usually a Jupyter kernel)
        # process, so it shares the GIL with the main thread. At the default 5 ms
        # GIL switch interval, a main thread busy in pure-Python starves the
        # server thread for up to a full interval per hand-off → tile-fetch TTFB
        # balloons ~20x (~0.6→13 ms), which is what makes an in-kernel grid's
        # low→high-res upgrade feel laggy vs a remote-routed kernel (measured
        # ~7-14x under a GIL-busy main thread). A shorter switch
        # interval lets the server thread interleave promptly (0.5 ms → ~1.3 ms
        # TTFB, 14x better). It is ~free in the common case: the server thread is
        # BLOCKED on its socket when idle, so it isn't runnable and triggers no
        # extra hand-offs; the small cost (~6% on a pure-Python loop) applies only
        # during a concurrent compute+request burst — exactly when prompt serving
        # matters. Tune/disable via OCDKIT_TILESERVE_SWITCHINTERVAL (0 = leave as-is).
        try:
            _swi = float(os.environ.get("OCDKIT_TILESERVE_SWITCHINTERVAL", "0.0005"))
            if _swi > 0 and sys.getswitchinterval() > _swi:
                sys.setswitchinterval(_swi)
        except Exception:
            pass

        # OCDKIT_TILESERVE_HOST=0.0.0.0 also accepts connections from OTHER machines —
        # needed when the notebook is opened on a different host than the kernel (the
        # iframe then targets the kernel host). There is no auth on this server, so only
        # expose it on a trusted network.
        server, thread, port = start_server()
        local_url = f"http://127.0.0.1:{port}"
        url = _public_url(port, local_url)
        _SERVER = {"thread": thread, "server": server, "url": url, "local_url": local_url}
        _install_transport(local_url)
        return url


def _public_url(port: int, local_url: str) -> str:
    """The base URL figures embed: ``local_url``, or the address the ocdkit VS
    Code extension forwarded it to when VS Code's remote server runs this kernel
    (see ``tileserve.vscode``). The kernel-channel transport keeps ``local_url``."""
    try:
        from . import bridge, vscode
        if bridge.transport_mode() == "comm":
            return local_url
        return vscode.public_url(port, local_url)
    except Exception as e:  # noqa: BLE001 - never break figures over forwarding
        print("[tileserve] VS Code forwarding:", e)
        return local_url


def _install_transport(url: str) -> None:
    """Route this kernel's tile requests over the kernel connection when the
    page cannot reach its loopback (VS Code remote server; see ``bridge``)."""
    try:
        from . import bridge
        bridge.install(url)
    except Exception as e:  # noqa: BLE001 - never break figures over the transport
        print("[tileserve] transport:", e)


def reset_server():
    """Tear down the running server so the NEXT call starts fresh with current
    code (the daemon thread does not hot-reload). Drops all sources + host
    state via the registered reset hooks."""
    global _SERVER, _OOP_CLIENT
    with _SERVER_LOCK:
        srv, _SERVER = _SERVER, None
    try:
        from . import bridge
        bridge.uninstall()
    except Exception:
        pass
    if srv is not None:
        if srv.get("oop") is not None:
            try:
                srv["oop"].close()
            except Exception:
                pass
            _OOP_CLIENT = None
        else:
            srv["server"].should_exit = True
            srv["thread"].join(timeout=2)            # frees the port for the next server
    _OOP_KNOWN.clear()
    with _LOCK:
        _SOURCES.clear()
        _CONTENT_SIDS.clear()
    for fn in _RESET_HOOKS:
        try:
            fn()
        except Exception as e:                       # noqa: BLE001
            print("[tileserve] reset hook:", e)
