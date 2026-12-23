"""Vector contour rendering for segmentation masks.

Two pipelines live here:

  ``vector_contours``           — legacy: find_boundaries → boundary_to_masks →
      affinity graph → ocdkit.array.spatial.get_contour → splprep/splev. Outline
      only. Kept for backwards compatibility.

  ``vector_contours_marching``  — preferred: single-pass marching-squares numba
      kernel + periodic Gaussian smooth. Supports fill / edge / per-cell
      colors (incl. ncolor-style dict-of-lists). Faster and cleaner.

  ``cells_to_polygons``         — data-only sibling of ``vector_contours_marching``:
      returns ``list[(verts_xy, fill_rgba)]``, one per boundary loop, for SVG /
      WebGL / non-matplotlib consumers. Same smoothing as the matplotlib path so
      visual output matches.

  ``cells_to_webgpu_mesh``      — triangulated mesh (CellMesh) ready for upload
      to WebGPU vertex/index buffers. Smoothing left for the vertex shader.
"""

from .imports import *
import matplotlib.path as mpath
from matplotlib.collections import PatchCollection, PathCollection
from scipy.interpolate import splprep, splev
from scipy.ndimage import gaussian_filter1d
from numba import njit


# Default Gaussian smoothing length, in pixels of contour arclength.
# 2*sqrt(2) ≈ 2.83 sits at the natural scale where 2-pixel zigzags from the
# marching-squares staircase are averaged out, while cell-shape harmonics with
# wavelength larger than the cell radius are preserved.
DEFAULT_SMOOTH_SIGMA = 2.0 * np.sqrt(2.0)


def vector_contours(fig,ax,mask, crop=None, smooth_factor=5, color = 'r', linewidth=1,
                    y_offset=0, x_offset=0,
                    pad=2,
                    mode='constant',
                    zorder=1,
                    ):

    msk = np.pad(mask,pad,mode='edge')

    # msk = np.pad(mask,pad,mode=mode)

    if crop is not None:
        # Crop the mask to the specified region
        msk = msk[crop]

    msk = np.pad(msk,1,mode='constant', constant_values=0)

    # set up dimensions
    dim = msk.ndim
    shape = msk.shape

    from ..array.spatial import (
        kernel_setup, get_neighbors,
        boundary_to_masks, masks_to_affinity, get_contour,
    )
    from skimage.segmentation import find_boundaries

    steps,inds,idx,fact,sign = kernel_setup(dim)

    # remove spur points - this method is way easier than running core._despur() on the priginal affinity graph
    bd = find_boundaries(msk,mode='inner',connectivity=2)
    msk, bounds, _ = boundary_to_masks(bd,binary_mask=msk>0,connectivity=1,min_size=0)

    # generate affinity graph
    coords = np.nonzero(msk)
    neighbors = get_neighbors(tuple(coords),steps,dim,shape) # shape (d,3**d,npix)
    affinity_graph =  masks_to_affinity(msk, coords, steps, inds, idx, fact, sign, dim, neighbors)

    # find contours
    contour_map, contour_list, unique_L = get_contour(msk,
                                                    affinity_graph,
                                                    coords,
                                                    neighbors,
                                                    cardinal_only=True)

    # List to hold patches
    patches = []
    for contour in contour_list:
        if len(contour) > 1:
            pts = np.stack([c[contour] for c in coords]).T[:, ::-1]  # YX to XY
            pts+= np.array([x_offset,y_offset])  # Apply offsets
            tck, u = splprep(pts.T, u=None, s=len(pts)/smooth_factor, per=1)
            u_new = np.linspace(u.min(), u.max(), len(pts))
            x_new, y_new = splev(u_new, tck, der=0)


            # Define the points of the polygon
            # points = np.column_stack([y_new-pad+y_offset, x_new-pad+x_offset])
            # points = np.column_stack([ x_new-pad+x_offset,y_new-pad+y_offset])
            # points = np.column_stack([ x_new-2*pad+x_offset,y_new-2*pad+y_offset])
            # points = np.column_stack([x_new-pad,y_new-pad])
            if isinstance(pad,tuple):
                # If pad is a tuple, apply it to x and y separately
                points = np.column_stack([x_new-(pad[0][0]+1), y_new-(pad[1][0]+1)])
            else:
                points = np.column_stack([x_new-(pad+1),y_new-(pad+1)])




            # Create a Path from the points
            path = mpath.Path(points, closed=True)

            # Create a PathPatch from the Path
            patch = mpatches.PathPatch(path, fill=None, edgecolor=color,
                                    #    linewidth= fig.dpi/72,
                                        linewidth=linewidth,
                                        zorder=zorder,
                                       capstyle='round')

            # ax.add_patch(patch)

            # Add patch to list
            patches.append(patch)

    # Create a PatchCollection from the list of patches
    # Add the PatchCollection to the axis/axes
    if isinstance(ax,list):
        for a in ax:
            patch_collection = PatchCollection(patches, match_original=True, snap=False)
            a.add_collection(patch_collection)
    else:
        patch_collection = PatchCollection(patches, match_original=True, snap=False)
        ax.add_collection(patch_collection)


# ===========================================================================
# Marching-squares pipeline (preferred path).
# ===========================================================================
#
# Bypasses the entire legacy chain (find_boundaries -> boundary_to_masks ->
# get_neighbors -> masks_to_affinity -> parametrize_contours) with one numba
# kernel that walks the dual lattice (corners between pixels) directly,
# emitting per-label closed polylines at sub-pixel coordinates.
#
# Cell pattern at a lattice corner (TL, TR, BL, BR) where each bit is 1 iff
# that cell == the active label. Bits: TL=8, TR=4, BL=2, BR=1.
#
# Edges around a corner: N (between TL,TR), E (TR,BR), S (BL,BR), W (TL,BL).
# An edge is part of L's boundary iff its two cells have different "is L"
# status. For non-saddle patterns the corner has exactly 0 or 2 such edges,
# and the 2-edge case pairs uniquely.
#
# ``_NEXT_DIR[pattern, entry_edge] = exit_direction`` (and exit_direction also
# encodes the direction of motion on leaving). Direction codes: N=0, E=1,
# S=2, W=3. -1 means "should not occur" (entry edge not part of pattern).
#
# Saddles (patterns 6 and 9) split into two separate crossings: pattern 6
# (TR,BL diagonal) pairs N<->E (around TR) and S<->W (around BL); pattern 9
# (TL,BR diagonal) pairs N<->W (around TL) and S<->E (around BR).

_NEXT_DIR = np.array([
    [-1, -1, -1, -1],   # 0  (no L cells)
    [-1,  2,  1, -1],   # 1  BR        edges E,S
    [-1, -1,  3,  2],   # 2  BL        edges S,W
    [-1,  3, -1,  1],   # 3  BL,BR     edges E,W
    [ 1,  0, -1, -1],   # 4  TR        edges N,E
    [ 2, -1,  0, -1],   # 5  TR,BR     edges N,S
    [ 1,  0,  3,  2],   # 6  TR,BL  -- saddle: N<->E, S<->W
    [ 3, -1, -1,  0],   # 7  TR,BL,BR  edges N,W
    [ 3, -1, -1,  0],   # 8  TL        edges N,W
    [ 3,  2,  1,  0],   # 9  TL,BR  -- saddle: N<->W, S<->E
    [ 2, -1,  0, -1],   # 10 TL,BL     edges N,S
    [ 1,  0, -1, -1],   # 11 TL,BL,BR  edges N,E
    [-1,  3, -1,  1],   # 12 TL,TR     edges E,W
    [-1, -1,  3,  2],   # 13 TL,TR,BR  edges S,W   (BL=0 is the outsider)
    [-1,  2,  1, -1],   # 14 TL,TR,BL  edges E,S   (BR=0 is the outsider)
    [-1, -1, -1, -1],   # 15 (all L, interior)
], dtype=np.int8)


@njit(cache=True)
def _trace_loops(labels, next_dir):
    """Trace every closed boundary loop of every label.

    A pixel side is part of a boundary when the label changes across it. Each
    such side belongs to exactly one loop, so counting them gives the exact
    number of points, and walking each one once gives every loop: one around
    each separate piece of a cell and one around each hole. The cell is always
    on the right of the direction of motion (y down), so a hole runs the other
    way round than the outline of a piece.

    Every loop has a top side, so loops start at the first top side that is
    not walked yet, in raster order. The first loop of a label therefore starts
    at the TL corner of its topmost-leftmost pixel.

    Returns concatenated (x, y) corners, per-loop offsets, and per-loop labels.
    """
    H, W = labels.shape

    # A loop has as many bottom sides as top sides, and as many right as left.
    n_sides = 0
    for i in range(H):
        for j in range(W):
            lab = labels[i, j]
            if lab > 0:
                if i == 0 or labels[i - 1, j] != lab:
                    n_sides += 2
                if j == 0 or labels[i, j - 1] != lab:
                    n_sides += 2

    out_xy = np.empty((n_sides, 2), dtype=np.float64)
    max_loops = n_sides // 4  # the shortest loop goes around one pixel
    offsets = np.zeros(max_loops + 1, dtype=np.int64)
    loop_labels = np.empty(max_loops, dtype=labels.dtype)
    walked = np.zeros((H, W), dtype=np.bool_)  # top sides

    cursor = 0
    n_loops = 0

    for sy in range(H):
        for sx in range(W):
            lab = labels[sy, sx]
            if lab <= 0 or walked[sy, sx]:
                continue
            if sy > 0 and labels[sy - 1, sx] == lab:
                continue

            y, x = sy, sx
            direction = 1  # E (along top edge of starting pixel)

            while True:
                out_xy[cursor, 0] = x
                out_xy[cursor, 1] = y
                cursor += 1

                if direction == 0:
                    y -= 1
                elif direction == 1:
                    walked[y, x] = True
                    x += 1
                elif direction == 2:
                    y += 1
                else:
                    x -= 1

                tl = (y > 0 and x > 0) and (labels[y - 1, x - 1] == lab)
                tr = (y > 0 and x < W) and (labels[y - 1, x] == lab)
                bl = (y < H and x > 0) and (labels[y, x - 1] == lab)
                br = (y < H and x < W) and (labels[y, x] == lab)

                pattern = 0
                if tl:
                    pattern |= 8
                if tr:
                    pattern |= 4
                if bl:
                    pattern |= 2
                if br:
                    pattern |= 1

                direction = int(next_dir[pattern, direction ^ 2])  # enter by the opposite edge

                # A loop can pass its start corner on the way (saddle), so it
                # is closed only when it is about to repeat its first side.
                if y == sy and x == sx and direction == 1:
                    break

            loop_labels[n_loops] = lab
            n_loops += 1
            offsets[n_loops] = cursor

    return out_xy, offsets[:n_loops + 1], loop_labels[:n_loops]


def _cell_loops(mask, x_offset=0.0, y_offset=0.0, dtype=np.float64):
    """Boundary loops of every cell in imshow coordinates (pixel centers on integers).

    Returns ``(ids, cells)``: the sorted label ids in ``mask`` and, for each,
    the list of its (N, 2) loops. The first one is the outline around the
    topmost-leftmost pixel of the cell.
    """
    # 64 bits hold any label id. The walk relies on the count of sides, so it
    # gets its own copy: another thread may be editing the mask.
    labels = np.array(mask, dtype=np.int64, order='C')
    pts, offsets, loop_labels = _trace_loops(labels, _NEXT_DIR)
    pts = pts.astype(dtype, copy=False)
    pts += np.array([x_offset - 0.5, y_offset - 0.5], dtype=dtype)

    order = np.argsort(loop_labels, kind='stable')
    loops = [pts[offsets[k]:offsets[k + 1]] for k in order.tolist()]
    ids, first = np.unique(loop_labels[order], return_index=True)
    bounds = [*first.tolist(), len(loops)]
    return ids, [loops[a:b] for a, b in zip(bounds, bounds[1:])]


def _gaussian_smooth_closed(P, sigma=2.0):
    if not sigma or sigma <= 0:
        return P
    x = gaussian_filter1d(P[:, 0], sigma=sigma, mode='wrap')
    y = gaussian_filter1d(P[:, 1], sigma=sigma, mode='wrap')
    return np.column_stack([x, y])


def _offset_closed_polygon(P, distance):
    """Shift each vertex of a closed polygon along the local inward normal.

    The Tier-2 walk traverses each label's boundary with the cell interior on
    the right of the direction of motion (in screen coords with y-down). For
    a forward tangent (tx, ty), the right-perpendicular pointing into the
    cell is (-ty, tx). At each vertex we average the inward normal of the
    incoming and outgoing edges, normalize, then shift by ``distance``.
    """
    if not distance:
        return P
    fwd = np.roll(P, -1, axis=0) - P
    n_fwd = np.column_stack([-fwd[:, 1], fwd[:, 0]])
    n_fwd /= np.maximum(np.linalg.norm(n_fwd, axis=1, keepdims=True), 1e-9)
    n_prev = np.roll(n_fwd, 1, axis=0)
    n = n_fwd + n_prev
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return P + distance * n


def _is_color_spec(x):
    """Quick check: does matplotlib think ``x`` is a single color?"""
    from matplotlib.colors import to_rgba
    try:
        to_rgba(x)
        return True
    except (ValueError, TypeError):
        return False


def _resolve_colors(colors, ids, default='r'):
    """RGBA of each label id in ``ids``, as a (len(ids), 4) array.

    Accepted shapes for ``colors``:
      - None                                                          → ``default``
      - a single color spec ('r', '#ff0000', RGBA tuple, ...)         → uniform
      - dict {label_id: color}                                        → per label
      - dict {color: [label_ids]}     (detected by list-like values)  → N-coloring
      - array-like indexed by label id (color specs or RGBA rows)     → indexed
      - callable lab -> color                                         → per call

    A label that ``colors`` does not cover gets ``default``.
    """
    from matplotlib.colors import to_rgba

    uniform = not isinstance(colors, dict) and _is_color_spec(colors)
    rgba = np.empty((len(ids), 4), dtype=np.float64)
    rgba[:] = to_rgba(colors if uniform else default)
    if colors is None or uniform:
        return rgba

    if callable(colors):
        for row, lab in enumerate(ids.tolist()):
            rgba[row] = to_rgba(colors(lab))
        return rgba

    if isinstance(colors, dict):
        pairs = colors.items()
        first_val = next(iter(colors.values()), None)
        if isinstance(first_val, (list, tuple, np.ndarray)) and not _is_color_spec(first_val):
            pairs = ((lab, color) for color, labels in pairs for lab in labels)
        rows = {lab: row for row, lab in enumerate(ids.tolist())}
        for lab, color in pairs:
            if lab in rows:
                rgba[rows[lab]] = to_rgba(color)
        return rgba

    arr = colors if isinstance(colors, np.ndarray) else np.asarray(colors, dtype=object)
    covered = np.flatnonzero(ids < len(arr))
    if arr.ndim == 2 and arr.shape[1] in (3, 4):
        rgba[covered, 3] = 1.0
        rgba[covered, :arr.shape[1]] = arr[ids[covered]]
    else:
        for row in covered.tolist():
            rgba[row] = to_rgba(arr[ids[row]])
    return rgba


def _kiss_offset(fig, ax, linewidth_pt):
    """Inward inset (in image pixels) implementing matplotlib-equivalent
    "stroke-alignment: inner". Inset by linewidth/2 along the inward
    normal so the stroke's OUTER extent lands exactly on the contour
    (same edge as the filled polygon would have).
    """
    try:
        pos = ax.get_position()
        fig_w_in, _ = fig.get_size_inches()
        ax_w_in = pos.width * fig_w_in
        xlim = ax.get_xlim()
        ax_w_data = abs(xlim[1] - xlim[0])
        if ax_w_in <= 0 or ax_w_data <= 0 or xlim == (0.0, 1.0):
            raise ValueError
        data_per_inch = ax_w_data / ax_w_in
        lw_inch = linewidth_pt / 72.0
        return lw_inch * data_per_inch * 0.5
    except (ValueError, ZeroDivisionError):
        return 0.5


def cells_to_polygons(mask, *, colors=None, default_color='r',
                      smooth_sigma=DEFAULT_SMOOTH_SIGMA,
                      offset=None,
                      x_offset=0.0, y_offset=0.0, return_labels=False):
    """Return per-cell smoothed closed polygons as Python data.

    There is one polygon per boundary loop, sorted by label: one around each
    separate piece of a cell and one around each hole. A hole runs the other way
    round than a piece, so filling all loops of a cell as ONE path (nonzero rule,
    the default in SVG and matplotlib) leaves its holes open.

    ``return_labels=True`` prepends each tuple with the integer cell label
    (``(label, verts_xy, fill_rgba)``) so callers can group the polygons by cell
    id — e.g. to highlight one cell's outline identically to the bulk render.

    Data-only sibling of :func:`vector_contours_marching` -- runs the same
    marching-squares + Gaussian smoothing pipeline but emits a list of
    ``(verts_xy, fill_rgba)`` tuples instead of building a PolyCollection.
    Use this when you need vector polygons for SVG / WebGL / custom canvas
    rendering without going through matplotlib.

    Parameters
    ----------
    mask : (H, W) int array
        Label matrix; 0 = background.
    colors : various
        Per-cell color spec. See ``_resolve_colors``. ``None`` and cells it does
        not cover fall back to ``default_color``.
    smooth_sigma : float
        Gaussian smoothing length in pixels of arclength. Set 0 for no smoothing.
    offset : float or None
        Inward inset along the local normal. ``None`` = 0.
    x_offset, y_offset : float
        Translation applied to all vertices (so the polygon lands in plot
        coordinates that aren't the raw image grid).

    Returns
    -------
    list of (ndarray (N, 2) float32, ndarray (4,) float64)
        (Closed) polygon vertices in (x, y) order, and the RGBA fill of the cell.
        Polygons are CLOSED (last vertex != first; caller is responsible for
        re-emitting the first vertex if their renderer needs an explicit close).
    """
    ids, cells = _cell_loops(mask, x_offset, y_offset)
    rgba = _resolve_colors(colors, ids, default_color)
    out = []
    for lab, loops, color in zip(ids.tolist(), cells, rgba):
        for loop in loops:
            contour = _offset_closed_polygon(_gaussian_smooth_closed(loop, smooth_sigma), offset)
            verts = contour.astype(np.float32, copy=False)
            out.append((lab, verts, color.copy()) if return_labels
                       else (verts, color.copy()))
    return out


def pack_label_contours(items) -> bytes:
    """Pack per-label contour polygons into a compact binary blob for a viewer.

    Layout (little-endian)::

        [n int32] [index n x (label, vert_offset, vert_count) int32]
        [verts M x 2 float32]

    ``items`` is an iterable of ``(label:int, verts:(N,2) float32)`` — e.g. the
    ``(label, verts, _)`` triples from ``cells_to_polygons(return_labels=True)``
    with the verts in whatever coordinates the client expects (typically FOV-
    normalised). A client reads ``n``, the index, then slices the flat vert array
    per entry — so it can stroke one cell's outline by id. A cell in several pieces
    or with holes has one entry per loop, all with its label. Returns ``bytes``.
    """
    idx, flat, off = [], [], 0
    for lab, verts in items:
        v = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 2)
        idx.append((int(lab), off, len(v)))
        flat.append(v)
        off += len(v)
    index = np.asarray(idx, "<i4") if idx else np.zeros((0, 3), "<i4")
    vrt = (np.concatenate(flat, 0).astype("<f4") if flat
           else np.zeros((0, 2), "<f4"))
    return np.asarray([len(idx)], "<i4").tobytes() + index.tobytes() + vrt.tobytes()


def _compound_path(loops):
    """One closed matplotlib path out of several (N, 2) loops."""
    verts = np.concatenate([part for loop in loops for part in (loop, loop[:1])])
    ends = np.cumsum([len(loop) + 1 for loop in loops])
    codes = np.full(len(verts), mpath.Path.LINETO, dtype=np.uint8)
    codes[ends - 1] = mpath.Path.CLOSEPOLY
    codes[0] = codes[ends[:-1]] = mpath.Path.MOVETO
    return mpath.Path(verts, codes)


def vector_contours_marching(fig, ax, mask, smooth_sigma=DEFAULT_SMOOTH_SIGMA,
                             offset=None, colors=None, color='r', linewidth=1,
                             fill=False, edge=True, alpha=None,
                             x_offset=0, y_offset=0, zorder=1):
    """Marching-squares vector contour renderer (preferred path).

    Single-pass numba kernel + periodic Gaussian smooth, rendered as one
    PathCollection with one compound path per cell: the cell itself (fill mode)
    or an annulus along each of its loops (outline mode). Every separate piece
    is drawn, and holes stay open. Adjacent cells' outlines kiss exactly at the
    shared boundary (no gap, no overlap) regardless of linewidth.

    Parameters
    ----------
    ax : Axes or sequence of Axes
        Where to draw. The stroke is ``linewidth`` points wide in each of them.
    offset : float or None
        Inward shift (in image pixels) of the contour along the local normal,
        applied after Gaussian smoothing.
        - ``None`` (default): auto-compute so adjacent cell strokes just touch
          at the shared boundary (kiss, no overlap). For ``fill=True`` the
          auto value is 0.
        - ``0.0``: contour sits on the geometric cell boundary.
        - ``0.5``: contour passes through the centers of the outermost pixels.
        - ``< 0``: push the contour outside the cell.
    smooth_sigma : float
        Periodic Gaussian smoothing applied to (x, y) along the contour.
        - sqrt(2) ≈ 1.41 :: minimum to suppress the pixel staircase
        - 2*sqrt(2) ≈ 2.83 :: removes 2-pixel zigzags (default)
        - 3*sqrt(2) ≈ 4.24 :: smoother / more stylized
    colors : None, color spec, dict, array-like, or callable
        Per-cell color control. See :func:`_resolve_colors`. ``None`` and cells it
        does not cover fall back to ``color``.
    fill : bool, default False
        If True, render filled cells. If False, only outlines (rendered as
        filled annuli for kiss-aligned strokes).
    edge : bool, default True
        Whether to stroke the outline when ``fill=True``.
    alpha : float or None
        Opacity applied uniformly to faces and edges.
    """
    ids, cells = _cell_loops(mask, x_offset, y_offset)
    if not cells:
        return
    rgba = _resolve_colors(colors, ids, color)
    cells = [[_offset_closed_polygon(_gaussian_smooth_closed(loop, smooth_sigma),
                                     offset if fill else None) for loop in loops]
             for loops in cells]

    for a in np.ravel(ax):
        if fill:
            paths = [_compound_path(loops) for loops in cells]
            style = dict(edgecolors=(rgba if edge else 'none'),
                         linewidths=(linewidth if edge else 0.0),
                         capstyle='round', joinstyle='round')
        else:
            ring_width = 2.0 * _kiss_offset(fig, a, linewidth)
            paths = [_compound_path([ring for loop in loops for ring in
                                     (loop, _offset_closed_polygon(loop, ring_width)[::-1])])
                     for loops in cells]
            style = dict(edgecolors='none')
        coll = PathCollection(paths, facecolors=rgba, zorder=zorder, **style)
        if alpha is not None:
            coll.set_alpha(alpha)
        a.add_collection(coll)


# ---------------------------------------------------------------------------
# WebGPU mesh export.
#
# Same geometry as the matplotlib path above, but emitted as triangulated
# meshes ready to upload to WebGPU vertex/index buffers.
#
# Two meshes per call:
#   - fill mesh:     polygon fans (one fan per separate piece, from its centroid)
#   - annulus mesh:  strip of triangles between outer and inner contours of
#                    every loop
#
# Both meshes share the same outer polygon vertices.
# ---------------------------------------------------------------------------


class CellMesh:
    """Triangulated geometry ready for upload to a WebGPU pipeline.

    Attributes
    ----------
    positions       : float32 (V, 2)
    normals         : float32 (V, 2)
    cell_ids        : uint32  (V,), row of the cell in color_lut and labels
    is_inner        : uint32  (V,)
    fill_indices    : uint32 (T_f, 3)
    outline_indices : uint32 (T_o, 3)
    color_lut       : float32 (n_cells+1, 4), row 0 is the background
    labels          : int64 (n_cells+1,), label id of each row
    """

    def __init__(self, positions, normals, cell_ids, is_inner,
                 fill_indices, outline_indices, color_lut, labels):
        self.positions = positions
        self.normals = normals
        self.cell_ids = cell_ids
        self.is_inner = is_inner
        self.fill_indices = fill_indices
        self.outline_indices = outline_indices
        self.color_lut = color_lut
        self.labels = labels

    def __repr__(self):
        return (f"CellMesh({len(self.positions)} verts; "
                f"{len(self.fill_indices)} fill tris, "
                f"{len(self.outline_indices)} outline tris; "
                f"{len(self.color_lut)} colors)")


def cells_to_webgpu_mesh(mask, colors=None, default_color='r',
                         x_offset=0.0, y_offset=0.0):
    """Triangulate a label matrix into a WebGPU-ready mesh.

    Emits the RAW marching-squares polygons (no smoothing, no offset). The
    shader can apply periodic smoothing as a vertex transform and synthesize
    the annulus inner ring as ``position + ring_width * normal``.

    Per-vertex normals are precomputed (averaged inward edge normals).

    Every piece and every hole of a cell gets an outline. The fill is a fan
    around the centroid of each piece, which covers its holes.
    """
    ids, cells = _cell_loops(mask, x_offset, y_offset, np.float32)
    labels = np.concatenate([[0], ids]).astype(np.int64)
    color_lut = np.zeros((len(labels), 4), dtype=np.float32)
    color_lut[1:] = _resolve_colors(colors, ids, default_color)

    pos_blocks = []
    nrm_blocks = []
    cid_blocks = []
    inner_blocks = []
    fill_idx = []
    out_idx = []
    vcount = 0

    for row, outer in ((row, loop) for row, loops in enumerate(cells, start=1)
                       for loop in loops):
        n = len(outer)

        fwd = np.roll(outer, -1, axis=0) - outer
        n_fwd = np.empty_like(outer)
        n_fwd[:, 0] = -fwd[:, 1]
        n_fwd[:, 1] = fwd[:, 0]
        n_fwd /= np.maximum(np.linalg.norm(n_fwd, axis=1, keepdims=True), 1e-9)
        normal = n_fwd + np.roll(n_fwd, 1, axis=0)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)

        centroid = outer.mean(axis=0).astype(np.float32)

        i_outer = vcount
        i_cent = vcount + n
        i_inner = vcount + n + 1

        pos_blocks.append(outer)
        nrm_blocks.append(normal)
        cid_blocks.append(np.full(n, row, dtype=np.uint32))
        inner_blocks.append(np.zeros(n, dtype=np.uint32))

        pos_blocks.append(centroid[None, :])
        nrm_blocks.append(np.zeros((1, 2), dtype=np.float32))
        cid_blocks.append(np.array([row], dtype=np.uint32))
        inner_blocks.append(np.zeros(1, dtype=np.uint32))

        pos_blocks.append(outer)
        nrm_blocks.append(normal)
        cid_blocks.append(np.full(n, row, dtype=np.uint32))
        inner_blocks.append(np.ones(n, dtype=np.uint32))

        ring = np.arange(n, dtype=np.uint32)
        if np.dot(outer[:, 0].astype(np.float64), fwd[:, 1]) > 0:  # negative area: a hole
            fill_tri = np.empty((n, 3), dtype=np.uint32)
            fill_tri[:, 0] = i_cent
            fill_tri[:, 1] = i_outer + ring
            fill_tri[:, 2] = i_outer + (ring + 1) % n
            fill_idx.append(fill_tri)

        annu_tri = np.empty((2 * n, 3), dtype=np.uint32)
        annu_tri[0::2, 0] = i_outer + ring
        annu_tri[0::2, 1] = i_outer + (ring + 1) % n
        annu_tri[0::2, 2] = i_inner + (ring + 1) % n
        annu_tri[1::2, 0] = i_outer + ring
        annu_tri[1::2, 1] = i_inner + (ring + 1) % n
        annu_tri[1::2, 2] = i_inner + ring
        out_idx.append(annu_tri)

        vcount += 2 * n + 1

    if not pos_blocks:
        return CellMesh(
            positions=np.empty((0, 2), dtype=np.float32),
            normals=np.empty((0, 2), dtype=np.float32),
            cell_ids=np.empty(0, dtype=np.uint32),
            is_inner=np.empty(0, dtype=np.uint32),
            fill_indices=np.empty((0, 3), dtype=np.uint32),
            outline_indices=np.empty((0, 3), dtype=np.uint32),
            color_lut=color_lut,
            labels=labels,
        )

    return CellMesh(
        positions=np.concatenate(pos_blocks, axis=0),
        normals=np.concatenate(nrm_blocks, axis=0),
        cell_ids=np.concatenate(cid_blocks, axis=0),
        is_inner=np.concatenate(inner_blocks, axis=0),
        fill_indices=np.concatenate(fill_idx, axis=0),
        outline_indices=np.concatenate(out_idx, axis=0),
        color_lut=color_lut,
        labels=labels,
    )


__all__ = [
    "vector_contours",
    "vector_contours_marching",
    "cells_to_polygons",
    "cells_to_webgpu_mesh",
    "CellMesh",
    "DEFAULT_SMOOTH_SIGMA",
]


# Clip a CLOSED contour to an axis-aligned rect (Liang-Barsky), returning
# OPEN inside polylines — sits next to cells_to_polygons; used by headless
# outline rendering where <clipPath> can't be relied on (PPTX convert drops it).
def _clip_contour_to_rect(pts, x0, y0, x1, y1):
    """Clip a CLOSED contour to an axis-aligned rect, returning a list of OPEN
    polylines (the inside portions). Unlike polygon clipping, boundary-following
    segments are omitted, so strokes don't draw a line along the clip edges. The
    clipped geometry is emitted WITHOUT a <clipPath> — PowerPoint convert-to-shapes
    DROPS clip-path on paths, so a clipped outline would otherwise show its full
    extent (poke past the tile frame) after convert. Liang-Barsky per segment."""
    def clip_seg(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        t0, t1 = 0.0, 1.0
        for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
            if p == 0.0:
                if q < 0.0:
                    return None
            else:
                r = q / p
                if p < 0.0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return ((a[0] + t0 * dx, a[1] + t0 * dy), (a[0] + t1 * dx, a[1] + t1 * dy), t0, t1)

    lines, cur = [], []
    n = len(pts)
    for i in range(n):
        res = clip_seg(pts[i], pts[(i + 1) % n])
        if res is None:                       # segment fully outside → break the run
            if len(cur) >= 2:
                lines.append(cur)
            cur = []
            continue
        pa, pb, t0, t1 = res
        if cur and t0 == 0.0:                 # continues from the previous segment
            cur.append(pb)
        else:                                 # entered the rect → start a new polyline
            if len(cur) >= 2:
                lines.append(cur)
            cur = [pa, pb]
        if t1 < 1.0:                          # segment exits the rect → end the run
            if len(cur) >= 2:
                lines.append(cur)
            cur = []
    if len(cur) >= 2:
        lines.append(cur)
    return lines
