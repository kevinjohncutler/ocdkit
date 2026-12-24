"""OpenSimplex noise in PyTorch, value for value the same as the ``opensimplex`` package (0.4.x), on any device.

``opensimplex`` (Kurt Spencer's 2014 OpenSimplex as ported by lmas) evaluates one point at a time on the CPU. This
module computes the same function for whole grids and for batches of grids, each with its own seed and scale:

    simplex_noise(shape, scale, seed)
        == OpenSimplex(seed).noiseNarray(*[np.arange(s) / scale for s in reversed(shape)])   (N = len(shape))

    simplex_noise_batched(shape, scales, seeds, flip=None)
        one such field per (scale, seed) pair, (F, *shape), in one kernel on CUDA

for N = 2, 3, 4. The seed handling is opensimplex's own (the 64-bit LCG that shuffles the permutation table, run on the
host for all seeds at once), so a seed gives the same field as ``OpenSimplex(seed)``. Points are evaluated in float64
and returned as float32; the difference from opensimplex is float32 rounding. (MPS has no float64, so there points are
evaluated in float32 and can differ by up to about 1e-4 at the few points where 3D and 4D OpenSimplex are
discontinuous, see below.)

How the algorithm maps onto tensors. At each point opensimplex finds the stretched-lattice cell, decides which region
of the cell the point is in, and from a cascade of comparisons picks a fixed number of lattice vertices (3 + 1 in 2D,
6 or 8 in 3D with 2 extra, 8 or 13 in 4D with 3 extra) whose kernels it sums. Which vertices depends only on the
outcome of those comparisons: the region, two vertex codes (``a_point``, ``b_point``), and two flags. Here that outcome
is computed for every point with the same comparisons in the same arithmetic (so ties at exact grid points break the
same way), packed into an integer key, and the vertices are looked up in a table built once from a transcription of
the per-region vertex logic (``_ext2``, ``_ext3``, ``_ext4``). Every point then sums the same number of table slots.
Following the reference exactly matters: 3D and 4D OpenSimplex omit a few vertices whose kernels still overlap the
point (up to about 1e-4 of the value), so summing over all nearby vertices would not reproduce it.

The lattice constants, gradient tables, and per-region vertex logic are transcribed from the opensimplex package
(https://github.com/lmas/opensimplex, MIT License, copyright its authors), itself a port of Kurt Spencer's
public-domain OpenSimplex. The opensimplex license text ships next to this file (OPENSIMPLEX_LICENSE.txt).
"""
from __future__ import annotations

import functools
import itertools

import numpy as np
import torch

from ..utils.gpu import triton_ready

__all__ = ['simplex_noise', 'simplex_noise_batched', 'simplex_tables']

# Constants of opensimplex.constants (the same decimal literals).
_STRETCH = {2: -0.211324865405187, 3: -1.0 / 6, 4: -0.138196601125011}
_SQUISH = {2: 0.366025403784439, 3: 1.0 / 3, 4: 0.309016994374947}
_NORM = {2: 47, 3: 103, 4: 30}
_GRADIENTS2 = [5, 2, 2, 5, -5, 2, -2, 5, 5, -2, 2, -5, -5, -2, -2, -5]
_GRADIENTS3 = [-11, 4, 4, -4, 11, 4, -4, 4, 11, 11, 4, 4, 4, 11, 4, 4, 4, 11,
               -11, -4, 4, -4, -11, 4, -4, -4, 11, 11, -4, 4, 4, -11, 4, 4, -4, 11,
               -11, 4, -4, -4, 11, -4, -4, 4, -11, 11, 4, -4, 4, 11, -4, 4, 4, -11,
               -11, -4, -4, -4, -11, -4, -4, -4, -11, 11, -4, -4, 4, -11, -4, 4, -4, -11]
_GRADIENTS4 = [3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3, 1, 1, 1, 1, 3,
               -3, 1, 1, 1, -1, 3, 1, 1, -1, 1, 3, 1, -1, 1, 1, 3,
               3, -1, 1, 1, 1, -3, 1, 1, 1, -1, 3, 1, 1, -1, 1, 3,
               -3, -1, 1, 1, -1, -3, 1, 1, -1, -1, 3, 1, -1, -1, 1, 3,
               3, 1, -1, 1, 1, 3, -1, 1, 1, 1, -3, 1, 1, 1, -1, 3,
               -3, 1, -1, 1, -1, 3, -1, 1, -1, 1, -3, 1, -1, 1, -1, 3,
               3, -1, -1, 1, 1, -3, -1, 1, 1, -1, -3, 1, 1, -1, -1, 3,
               -3, -1, -1, 1, -1, -3, -1, 1, -1, -1, -3, 1, -1, -1, -1, 3,
               3, 1, 1, -1, 1, 3, 1, -1, 1, 1, 3, -1, 1, 1, 1, -3,
               -3, 1, 1, -1, -1, 3, 1, -1, -1, 1, 3, -1, -1, 1, 1, -3,
               3, -1, 1, -1, 1, -3, 1, -1, 1, -1, 3, -1, 1, -1, 1, -3,
               -3, -1, 1, -1, -1, -3, 1, -1, -1, -1, 3, -1, -1, -1, 1, -3,
               3, 1, -1, -1, 1, 3, -1, -1, 1, 1, -3, -1, 1, 1, -1, -3,
               -3, 1, -1, -1, -1, 3, -1, -1, -1, 1, -3, -1, -1, 1, -1, -3,
               3, -1, -1, -1, 1, -3, -1, -1, 1, -1, -3, -1, 1, -1, -1, -3,
               -3, -1, -1, -1, -1, -3, -1, -1, -1, -1, -3, -1, -1, -1, -1, -3]

# Points evaluated per chunk (bounds the float64 temporaries to a few hundred MB).
CHUNK = 1 << 22


# ---------------------------------------------------------------------------------------------------- seeds
_M64 = 1 << 64
_LCG_A = 6364136223846793005
_LCG_C = 1442695040888963407


@functools.lru_cache(maxsize=1)
def _lcg_jumps():
    """(A_t, C_t) with state_t = A_t * seed + C_t (mod 2^64) for the 256 LCG states the shuffle uses (t = 4..259)."""
    a, c, A, C = 1, 0, [], []
    for t in range(1, 260):
        a, c = (a * _LCG_A) % _M64, (c * _LCG_A + _LCG_C) % _M64
        if t >= 4:
            A.append(a)
            C.append(c)
    return np.array(A, np.uint64), np.array(C, np.uint64)


def _seed_list(seeds):
    if torch.is_tensor(seeds):
        seeds = seeds.reshape(-1).tolist()
    return [int(s) for s in np.asarray(seeds, dtype=object).reshape(-1)]


def _permutations(seeds):
    """opensimplex.internals._init for many seeds at once: (F, 256) int64 permutation tables."""
    seeds = _seed_list(seeds)
    F = len(seeds)
    A, C = _lcg_jumps()
    u = np.array([s % _M64 for s in seeds], np.uint64)
    with np.errstate(over='ignore'):
        st = (u[:, None] * A[None, :] + C[None, :]).view(np.int64)     # signed states, column j is i = 255 - j
    m = np.arange(256, 0, -1, dtype=np.int64)                          # i + 1
    r = ((st % m + 31) % m).tolist()                                   # Python's (seed + 31) % (i + 1)
    # perm[i] = source[r]; source[r] = source[i], for i = 255..0: a Fisher-Yates shuffle of source in place
    perm = np.empty((F, 256), np.int64)
    for f in range(F):
        src, rf = list(range(256)), r[f]
        for j in range(256):
            i, k = 255 - j, rf[j]
            src[i], src[k] = src[k], src[i]
        perm[f] = src
    return perm


def simplex_tables(seeds, dim):
    """Host tables for ``seeds``: permutation (F, 256) int64 and the gradient each final hash selects (F, 256, dim).

    The gradient of lattice vertex (x, y[, z[, w]]) is ``grad[(h + last) & 255]`` with ``h = perm[x & 255]`` chained
    through ``h = perm[(h + c) & 255]`` for the middle coordinates, as opensimplex's ``_extrapolateN``.
    """
    perm = _permutations(seeds)
    if dim == 2:
        idx = perm & 0x0E
        g = np.asarray(_GRADIENTS2, np.float64)
    elif dim == 3:
        idx = (perm % 24) * 3                                          # perm_grad_index3
        g = np.asarray(_GRADIENTS3, np.float64)
    elif dim == 4:
        idx = perm & 0xFC
        g = np.asarray(_GRADIENTS4, np.float64)
    else:
        raise ValueError(f'OpenSimplex is defined for 2, 3, or 4 dimensions, not {dim}')
    grad = g[idx[..., None] + np.arange(dim)]
    return perm, grad


# ---------------------------------------------------------------------------------------------------- vertex tables
# Key of a point: ((region * 2 + flag_a) * 2 + flag_b) * 256 + a_point * 16 + b_point. Flags: in the simplex regions,
# flag_a = "the origin vertex is one of the closest two" and flag_b = "b is closer than a" (only meaningful with
# flag_a); in the rectified regions (3D octahedron, 4D dispentachora), the a/b "further side" or "bigger side" flags.

def _ext2(r, fa, fb, a, b):
    if r == 0:
        if fa:
            return [(1, -1) if fb else (-1, 1)]
        return [(1, 1)]
    if fa:
        return [(2, 0) if fb else (0, 2)]
    return [(0, 0)]


def _ext3(r, fa, fb, a, b):
    e = [[0, 0, 0], [0, 0, 0]]
    if r == 0:                                       # tetrahedron at (0,0,0)
        if fa:
            c = b if fb else a
            e[0][0], e[1][0] = (-1, 0) if not c & 1 else (1, 1)
            if not c & 2:
                e[1 if not c & 1 else 0][1] = -1
            else:
                e[0][1] = e[1][1] = 1
            e[0][2], e[1][2] = (0, -1) if not c & 4 else (1, 1)
        else:
            c = a | b
            for k, bit in enumerate((1, 2, 4)):
                e[0][k], e[1][k] = (0, -1) if not c & bit else (1, 1)
    elif r == 1:                                     # tetrahedron at (1,1,1)
        if fa:
            c = b if fb else a
            e[0][0], e[1][0] = (2, 1) if c & 1 else (0, 0)
            if c & 2:
                e[0][1] = e[1][1] = 1
                e[1 if c & 1 else 0][1] += 1
            e[0][2], e[1][2] = (1, 2) if c & 4 else (0, 0)
        else:
            c = a & b
            for k, bit in enumerate((1, 2, 4)):
                e[0][k], e[1][k] = (1, 2) if c & bit else (0, 0)
    else:                                            # octahedron
        def neg_one(c):                              # a permutation of (1,1,-1): -1 on the first axis not in c
            return [(-1, 1, 1), (1, -1, 1), (1, 1, -1)][0 if not c & 1 else 1 if not c & 2 else 2]

        def two(c):                                  # a permutation of (0,0,2): 2 on the first axis in c
            return [(2, 0, 0), (0, 2, 0), (0, 0, 2)][0 if c & 1 else 1 if c & 2 else 2]
        if fa == fb:
            if fa:
                e = [(1, 1, 1), two(a & b)]
            else:
                e = [(0, 0, 0), neg_one(a | b)]
        else:
            c1, c2 = (a, b) if fa else (b, a)
            e = [neg_one(c1), two(c2)]
    return [tuple(v) for v in e]


def _ext4(r, fa, fb, a, b):
    e = [[0] * 4 for _ in range(3)]
    if r == 0:                                       # pentachoron at (0,0,0,0)
        if fa:
            c = b if fb else a
            e[0][0], e[1][0], e[2][0] = (-1, 0, 0) if not c & 1 else (1, 1, 1)
            if not c & 2:
                e[0 if c & 1 else 1][1] -= 1
            else:
                e[0][1] = e[1][1] = e[2][1] = 1
            if not c & 4:
                if c & 3:
                    e[0 if (c & 3) == 3 else 1][2] -= 1
                else:
                    e[2][2] -= 1
            else:
                e[0][2] = e[1][2] = e[2][2] = 1
            e[0][3], e[1][3], e[2][3] = (0, 0, -1) if not c & 8 else (1, 1, 1)
        else:
            c = a | b
            e[0][0], e[1][0], e[2][0] = (0, -1, 0) if not c & 1 else (1, 1, 1)
            if not c & 2:
                e[1 if c & 1 else 2][1] -= 1
            else:
                e[0][1] = e[1][1] = e[2][1] = 1
            if not c & 4:
                e[1 if (c & 3) == 3 else 2][2] -= 1
            else:
                e[0][2] = e[1][2] = e[2][2] = 1
            e[0][3], e[1][3], e[2][3] = (0, 0, -1) if not c & 8 else (1, 1, 1)
    elif r == 1:                                     # pentachoron at (1,1,1,1)
        if fa:
            c = b if fb else a
            e[0][0], e[1][0], e[2][0] = (2, 1, 1) if c & 1 else (0, 0, 0)
            if c & 2:
                e[0][1] = e[1][1] = e[2][1] = 1
                e[1 if c & 1 else 0][1] += 1
            if c & 4:
                e[0][2] = e[1][2] = e[2][2] = 1
                if (c & 3) != 3:
                    e[0 if (c & 3) == 0 else 1][2] += 1
                else:
                    e[2][2] += 1
            e[0][3], e[1][3], e[2][3] = (1, 1, 2) if c & 8 else (0, 0, 0)
        else:
            c = a & b
            e[0][0], e[1][0], e[2][0] = (1, 2, 1) if c & 1 else (0, 0, 0)
            if c & 2:
                e[0][1] = e[1][1] = e[2][1] = 1
                e[2 if c & 1 else 1][1] += 1
            if c & 4:
                e[0][2] = e[1][2] = e[2][2] = 1
                e[2 if c & 3 else 1][2] += 1
            e[0][3], e[1][3], e[2][3] = (1, 1, 2) if c & 8 else (0, 0, 0)
    else:
        def first(c, bit_set):                       # first of x, y, z whose bit is (set / clear), else w
            for k in range(3):
                if bool(c & (1 << k)) == bit_set:
                    return k
            return 3

        def low_pair(c):                             # "each 0 replaced with -1" pair (first dispentachoron)
            p = [[0] * 4, [0] * 4]
            p[0][0], p[1][0] = (-1, 0) if not c & 1 else (1, 1)
            if not c & 2:
                p[0 if c & 1 else 1][1] -= 1
            else:
                p[0][1] = p[1][1] = 1
            if not c & 4:
                p[0 if (c & 3) == 3 else 1][2] -= 1
            else:
                p[0][2] = p[1][2] = 1
            p[0][3], p[1][3] = (0, -1) if not c & 8 else (1, 1)
            return p

        def high_pair(c):                            # "each 1 replaced with 2" pair (second dispentachoron)
            p = [[0] * 4, [0] * 4]
            p[0][0], p[1][0] = (2, 1) if c & 1 else (0, 0)
            if c & 2:
                p[0][1] = p[1][1] = 1
                p[0 if not c & 1 else 1][1] += 1
            if c & 4:
                p[0][2] = p[1][2] = 1
                p[0 if (c & 3) == 0 else 1][2] += 1
            p[0][3], p[1][3] = (1, 2) if c & 8 else (0, 0)
            return p

        if r == 2:                                   # first dispentachoron
            if fa == fb:
                if fa:
                    c1, c2 = a | b, a & b
                    for k in range(4):
                        e[0][k], e[1][k] = (0, -1) if not c1 & (1 << k) else (1, 1)
                    e[2][first(c2, True)] = 2
                else:
                    e[0], e[1] = low_pair(a | b)
                    e[2] = [0, 0, 0, 0]
            else:
                c1, c2 = (a, b) if fa else (b, a)
                e[0], e[1] = low_pair(c1)
                e[2][first(c2, True)] = 2
        else:                                        # second dispentachoron
            if fa == fb:
                if fa:
                    c1, c2 = a & b, a | b
                    k = first(c1, True)
                    e[0][k], e[1][k] = 1, 2
                    e[2] = [1, 1, 1, 1]
                    e[2][first(c2, False)] = -1
                else:
                    e[0], e[1] = high_pair(a & b)
                    e[2] = [1, 1, 1, 1]
            else:
                c1, c2 = (a, b) if fa else (b, a)
                e[0], e[1] = high_pair(c1)
                e[2] = [1, 1, 1, 1]
                e[2][first(c2, False)] = -1
    return [tuple(v) for v in e]


# Fixed vertices of each region, in opensimplex's order of summation.
_BASE = {
    2: [[(1, 0), (0, 1), (0, 0)], [(1, 0), (0, 1), (1, 1)]],
    3: [[(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
        [(1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)],
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1)]],
    4: [[(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)],
        [(1, 1, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1), (1, 1, 1, 1)],
        [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
         (1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)],
        [(1, 1, 1, 0), (1, 1, 0, 1), (1, 0, 1, 1), (0, 1, 1, 1),
         (1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1), (0, 1, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)]],
}
_EXT = {2: _ext2, 3: _ext3, 4: _ext4}
_FAR = 1e3     # displacement of an unused slot (its kernel is zero)


@functools.lru_cache(maxsize=None)
def _slot_tables_host(dim):
    """(4096, S, dim) lattice offsets and (4096, S, dim) displacements of the vertices each key sums."""
    S = max(len(b) for b in _BASE[dim]) + {2: 1, 3: 2, 4: 3}[dim]
    lat = np.zeros((4096, S, dim), np.int64)
    disp = np.full((4096, S, dim), _FAR, np.float64)
    sq = _SQUISH[dim]
    for r, base in enumerate(_BASE[dim]):
        for fa, fb, a, b in itertools.product((0, 1), (0, 1), range(16), range(16)):
            key = ((r * 2 + fa) * 2 + fb) * 256 + a * 16 + b
            verts = list(base) + _EXT[dim](r, fa, fb, a, b)
            slots = list(range(len(base))) + list(range(S - len(verts) + len(base), S))
            for s, v in zip(slots, verts):
                lat[key, s] = v
                disp[key, s] = np.asarray(v, np.float64) + sum(v) * sq
    return lat, disp


@functools.lru_cache(maxsize=16)
def _slot_tables(dim, device, dtype):
    lat, disp = _slot_tables_host(dim)
    return torch.as_tensor(lat, device=device), torch.as_tensor(disp, device=device, dtype=dtype)


# ---------------------------------------------------------------------------------------------------- keys
def _sum(xs):
    t = xs[0]
    for x in xs[1:]:
        t = t + x
    return t


def _pick(m, x, y):
    return torch.where(m, x, y)


def _key2(ins, s):
    x, y = ins
    r1 = s > 1
    z0 = 1 - s
    z1 = 2 - s
    fa = _pick(r1, (z1 < x) | (z1 < y), (z0 > x) | (z0 > y))
    fb = x > y
    return ((r1.long() * 2 + fa.long()) * 2 + fb.long()) * 256


def _closest_two(scores, points, cmp_ge, cmp_gt):
    """The running "a/b closest two" update of the simplex regions: start from the first two scores, then each further
    score replaces the further of a and b when closer (``cmp_ge``/``cmp_gt`` are >= / > or <= / <)."""
    a_s, b_s = scores[0], scores[1]
    a_p = torch.full_like(a_s, points[0], dtype=torch.long)
    b_p = torch.full_like(a_s, points[1], dtype=torch.long)
    for sc, pt in zip(scores[2:], points[2:]):
        m1 = cmp_ge(a_s, b_s) & cmp_gt(sc, b_s)
        m2 = ~m1 & ~cmp_ge(a_s, b_s) & cmp_gt(sc, a_s)
        b_s, b_p = _pick(m1, sc, b_s), _pick(m1, pt, b_p)
        a_s, a_p = _pick(m2, sc, a_s), _pick(m2, pt, a_p)
    return a_s, a_p, b_s, b_p


def _ge(a, b):
    return a >= b


def _gt(a, b):
    return a > b


def _le(a, b):
    return a <= b


def _lt(a, b):
    return a < b


def _simplex_region(ins, s, origin_far, low):
    """Region at the origin vertex (``low``) or at the all-ones vertex: a/b points and the two flags."""
    D = len(ins)
    if low:
        pts = [1 << k for k in range(D)]
        a_s, a_p, b_s, b_p = _closest_two(list(ins), pts, _ge, _gt)
        u = 1 - s
        fa = (u > a_s) | (u > b_s)
        fb = fa & (b_s > a_s)
    else:
        full = (1 << D) - 1
        pts = [full ^ (1 << k) for k in range(D)]
        a_s, a_p, b_s, b_p = _closest_two(list(ins), pts, _le, _lt)
        u = origin_far - s
        fa = (u < a_s) | (u < b_s)
        fb = fa & (b_s < a_s)
    return fa, fb, a_p, b_p


def _octahedron(ins):
    x, y, z = ins
    p1 = x + y
    m = p1 > 1
    a_s, a_p, a_f = _pick(m, p1 - 1, 1 - p1), _pick(m, 3, 4), m
    p2 = x + z
    m = p2 > 1
    b_s, b_p, b_f = _pick(m, p2 - 1, 1 - p2), _pick(m, 5, 2), m
    p3 = y + z
    m3 = p3 > 1
    score = _pick(m3, p3 - 1, 1 - p3)
    c1 = (a_s <= b_s) & (a_s < score)
    c2 = ~c1 & (a_s > b_s) & (b_s < score)
    a_p, a_f = _pick(c1, _pick(m3, 6, 1), a_p), _pick(c1, m3, a_f)
    b_p, b_f = _pick(c2, _pick(m3, 6, 1), b_p), _pick(c2, m3, b_f)
    return a_f, b_f, a_p, b_p


def _dispentachoron(ins, s, first):
    x, y, z, w = ins
    if first:
        big, gt, ge = (3, 12, 5, 10, 9, 6), _gt, _ge
    else:
        big, gt, ge = (12, 3, 10, 5, 6, 9), _lt, _le
    m = gt(x + y, z + w)
    a_s, a_p = _pick(m, x + y, z + w), _pick(m, big[0], big[1])
    m = gt(x + z, y + w)
    b_s, b_p = _pick(m, x + z, y + w), _pick(m, big[2], big[3])
    m = gt(x + w, y + z)
    score, pt = _pick(m, x + w, y + z), _pick(m, big[4], big[5])
    c1 = ge(a_s, b_s) & gt(score, b_s)
    c2 = ~c1 & ~ge(a_s, b_s) & gt(score, a_s)
    b_s, b_p = _pick(c1, score, b_s), _pick(c1, pt, b_p)
    a_s, a_p = _pick(c2, score, a_s), _pick(c2, pt, a_p)
    a_big = torch.ones_like(m)
    b_big = torch.ones_like(m)
    base = (2 - s) if first else (3 - s)
    for k, v in enumerate(ins):
        p = base + v
        pt = (1 << k) if first else (15 ^ (1 << k))
        c1 = ge(a_s, b_s) & gt(p, b_s)
        c2 = ~c1 & ~ge(a_s, b_s) & gt(p, a_s)
        b_s, b_p, b_big = _pick(c1, p, b_s), _pick(c1, pt, b_p), b_big & ~c1
        a_s, a_p, a_big = _pick(c2, p, a_s), _pick(c2, pt, a_p), a_big & ~c2
    return a_big, b_big, a_p, b_p


def _pack(r, fa, fb, a, b):
    return ((r * 2 + fa.long()) * 2 + fb.long()) * 256 + a * 16 + b


def _key3(ins, s):
    r0 = s <= 1
    r1 = ~r0 & (s >= 2)
    k0 = _pack(0, *_simplex_region(ins, s, None, True))
    k1 = _pack(1, *_simplex_region(ins, s, 3, False))
    k2 = _pack(2, *_octahedron(ins))
    return _pick(r0, k0, _pick(r1, k1, k2))


def _key4(ins, s):
    r0 = s <= 1
    r1 = ~r0 & (s >= 3)
    r2 = ~r0 & ~r1 & (s <= 2)
    k0 = _pack(0, *_simplex_region(ins, s, None, True))
    k1 = _pack(1, *_simplex_region(ins, s, 4, False))
    k2 = _pack(2, *_dispentachoron(ins, s, True))
    k3 = _pack(3, *_dispentachoron(ins, s, False))
    return _pick(r0, k0, _pick(r1, k1, _pick(r2, k2, k3)))


_KEY = {2: _key2, 3: _key3, 4: _key4}


# ---------------------------------------------------------------------------------------------------- evaluation
def _noise_points(c, fid, perm, grad, dim):
    """OpenSimplex at points ``c`` (list of dim tensors x, y[, z[, w]], one value per point) of fields ``fid``."""
    st, sq = _STRETCH[dim], _SQUISH[dim]
    so = _sum(c) * st
    xs = [v + so for v in c]
    xsb = [torch.floor(v) for v in xs]
    sqo = _sum(xsb) * sq
    ins = [v - b for v, b in zip(xs, xsb)]
    s = _sum(ins)
    d0 = [v - (b + sqo) for v, b in zip(c, xsb)]
    key = _KEY[dim](ins, s)
    lat_t, disp_t = _slot_tables(dim, c[0].device, c[0].dtype)
    xsb = [b.long() for b in xsb]
    poff = fid * 256
    value = torch.zeros_like(c[0])
    for slot in range(lat_t.shape[1]):
        L = lat_t[:, slot][key]                       # (n, dim)
        V = disp_t[:, slot][key]
        d = [d0[k] - V[:, k] for k in range(dim)]
        attn = 2 - d[0] * d[0]
        for k in range(1, dim):
            attn = attn - d[k] * d[k]
        h = perm[poff + ((xsb[0] + L[:, 0]) & 255)]
        for k in range(1, dim - 1):
            h = perm[poff + ((h + xsb[k] + L[:, k]) & 255)]
        g = grad[poff + ((h + xsb[dim - 1] + L[:, dim - 1]) & 255)]   # (n, dim)
        ext = g[:, 0] * d[0]
        for k in range(1, dim):
            ext = ext + g[:, k] * d[k]
        a2 = attn * attn
        value = value + torch.where(attn > 0, a2 * a2 * ext, torch.zeros_like(ext))
    return value / _NORM[dim]


# ---------------------------------------------------------------------------------------------------- Triton (CUDA)
# The same computation in one kernel per batch: coordinates, cell, key, and the slot sum per point. The key is
# computed in float64 with FMA contraction off (enable_fp_fusion=False) and IEEE division, so every comparison sees
# the values opensimplex sees. The slot sum is float64 too (cheap next to the memory traffic).
try:
    import triton
    import triton.language as tl
except ImportError:      # no Triton: the tensor path runs everywhere
    triton = None

if triton is not None:

    @triton.jit
    def _two_ge(a_s, a_p, b_s, b_p, sc, pt):         # closest-two update, >= / > (region at the origin)
        m1 = (a_s >= b_s) & (sc > b_s)
        m2 = (a_s < b_s) & (sc > a_s)
        return tl.where(m2, sc, a_s), tl.where(m2, pt, a_p), tl.where(m1, sc, b_s), tl.where(m1, pt, b_p)

    @triton.jit
    def _two_le(a_s, a_p, b_s, b_p, sc, pt):         # closest-two update, <= / < (region at the all-ones vertex)
        m1 = (a_s <= b_s) & (sc < b_s)
        m2 = (a_s > b_s) & (sc < a_s)
        return tl.where(m2, sc, a_s), tl.where(m2, pt, a_p), tl.where(m1, sc, b_s), tl.where(m1, pt, b_p)

    @triton.jit
    def _tpack(r, fa, fb, a, b):
        return ((r * 2 + fa.to(tl.int32)) * 2 + fb.to(tl.int32)) * 256 + a * 16 + b

    @triton.jit
    def _side_ge(a_s, a_p, a_big, b_s, b_p, b_big, p, pt):
        c1 = (a_s >= b_s) & (p > b_s)
        c2 = (a_s < b_s) & (p > a_s)
        return (tl.where(c2, p, a_s), tl.where(c2, pt, a_p), a_big & (c2 == 0),
                tl.where(c1, p, b_s), tl.where(c1, pt, b_p), b_big & (c1 == 0))

    @triton.jit
    def _side_le(a_s, a_p, a_big, b_s, b_p, b_big, p, pt):
        c1 = (a_s <= b_s) & (p < b_s)
        c2 = (a_s > b_s) & (p < a_s)
        return (tl.where(c2, p, a_s), tl.where(c2, pt, a_p), a_big & (c2 == 0),
                tl.where(c1, p, b_s), tl.where(c1, pt, b_p), b_big & (c1 == 0))

    @triton.jit
    def _simplex_kernel(OUT, FS, FLIP, PERM, GRAD, LAT, DISP, CONST, total, P, N0, N1, N2, N3,
                NORM: tl.constexpr, D: tl.constexpr, NSLOT: tl.constexpr, HAS_FLIP: tl.constexpr,
                BLOCK: tl.constexpr):
        STR = tl.load(CONST + 0)                     # float64 (a float constexpr would be rounded to float32)
        SQ = tl.load(CONST + 1)
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        msk = offs < total
        f = offs // P
        p = offs % P
        # noise coordinate k runs along array axis D - 1 - k; N0.. are the sizes in noise-coordinate order
        ix = p % N0
        p = p // N0
        iy = p % N1
        p = p // N1
        iz = p % N2
        p = p // N2
        iw = p % N3
        if HAS_FLIP:
            ix = tl.where(tl.load(FLIP + f * 4 + 0, mask=msk, other=0) != 0, N0 - 1 - ix, ix)
            iy = tl.where(tl.load(FLIP + f * 4 + 1, mask=msk, other=0) != 0, N1 - 1 - iy, iy)
            iz = tl.where(tl.load(FLIP + f * 4 + 2, mask=msk, other=0) != 0, N2 - 1 - iz, iz)
            iw = tl.where(tl.load(FLIP + f * 4 + 3, mask=msk, other=0) != 0, N3 - 1 - iw, iw)
        fs = tl.load(FS + f, mask=msk, other=1.0)
        x = ix.to(tl.float64) / fs                 # float64 division is correctly rounded
        y = iy.to(tl.float64) / fs
        z = iz.to(tl.float64) / fs
        w = iw.to(tl.float64) / fs
        if D == 2:
            so = (x + y) * STR
        elif D == 3:
            so = (x + y + z) * STR
        else:
            so = (x + y + z + w) * STR
        xs = x + so
        ys = y + so
        zs = z + so
        ws = w + so
        xb = tl.floor(xs)
        yb = tl.floor(ys)
        zb = tl.floor(zs)
        wb = tl.floor(ws)
        if D == 2:
            sqo = (xb + yb) * SQ
        elif D == 3:
            sqo = (xb + yb + zb) * SQ
        else:
            sqo = (xb + yb + zb + wb) * SQ
        xi = xs - xb
        yi = ys - yb
        zi = zs - zb
        wi = ws - wb
        dx0 = x - (xb + sqo)
        dy0 = y - (yb + sqo)
        dz0 = z - (zb + sqo)
        dw0 = w - (wb + sqo)
        one = tl.full(xi.shape, 1, tl.int32)
        if D == 2:
            s = xi + yi
            r1 = s > 1
            z0 = 1 - s
            z1 = 2 - s
            fa = tl.where(r1, (z1 < xi) | (z1 < yi), (z0 > xi) | (z0 > yi))
            key = _tpack(r1.to(tl.int32), fa, xi > yi, one * 0, one * 0)
        elif D == 3:
            s = xi + yi + zi
            # tetrahedron at (0,0,0)
            a_s, a_p, b_s, b_p = _two_ge(xi, one * 1, yi, one * 2, zi, one * 4)
            u = 1 - s
            fa = (u > a_s) | (u > b_s)
            k0 = _tpack(one * 0, fa, fa & (b_s > a_s), a_p, b_p)
            # tetrahedron at (1,1,1)
            a_s, a_p, b_s, b_p = _two_le(xi, one * 6, yi, one * 5, zi, one * 3)
            u = 3 - s
            fa = (u < a_s) | (u < b_s)
            k1 = _tpack(one * 1, fa, fa & (b_s < a_s), a_p, b_p)
            # octahedron
            p1 = xi + yi
            m = p1 > 1
            a_s = tl.where(m, p1 - 1, 1 - p1)
            a_p = tl.where(m, one * 3, one * 4)
            a_f = m
            p2 = xi + zi
            m = p2 > 1
            b_s = tl.where(m, p2 - 1, 1 - p2)
            b_p = tl.where(m, one * 5, one * 2)
            b_f = m
            p3 = yi + zi
            m3 = p3 > 1
            sc = tl.where(m3, p3 - 1, 1 - p3)
            c1 = (a_s <= b_s) & (a_s < sc)
            c2 = (a_s > b_s) & (b_s < sc)
            pt = tl.where(m3, one * 6, one * 1)
            k2 = _tpack(one * 2, tl.where(c1, m3, a_f), tl.where(c2, m3, b_f),
                       tl.where(c1, pt, a_p), tl.where(c2, pt, b_p))
            key = tl.where(s <= 1, k0, tl.where(s >= 2, k1, k2))
        else:
            s = xi + yi + zi + wi
            # pentachoron at (0,0,0,0)
            a_s, a_p, b_s, b_p = _two_ge(xi, one * 1, yi, one * 2, zi, one * 4)
            a_s, a_p, b_s, b_p = _two_ge(a_s, a_p, b_s, b_p, wi, one * 8)
            u = 1 - s
            fa = (u > a_s) | (u > b_s)
            k0 = _tpack(one * 0, fa, fa & (b_s > a_s), a_p, b_p)
            # pentachoron at (1,1,1,1)
            a_s, a_p, b_s, b_p = _two_le(xi, one * 14, yi, one * 13, zi, one * 11)
            a_s, a_p, b_s, b_p = _two_le(a_s, a_p, b_s, b_p, wi, one * 7)
            u = 4 - s
            fa = (u < a_s) | (u < b_s)
            k1 = _tpack(one * 1, fa, fa & (b_s < a_s), a_p, b_p)
            # first dispentachoron
            m = (xi + yi) > (zi + wi)
            a_s = tl.where(m, xi + yi, zi + wi)
            a_p = tl.where(m, one * 3, one * 12)
            m = (xi + zi) > (yi + wi)
            b_s = tl.where(m, xi + zi, yi + wi)
            b_p = tl.where(m, one * 5, one * 10)
            m = (xi + wi) > (yi + zi)
            sc = tl.where(m, xi + wi, yi + zi)
            a_s, a_p, b_s, b_p = _two_ge(a_s, a_p, b_s, b_p, sc, tl.where(m, one * 9, one * 6))
            a_big = one > 0
            b_big = one > 0
            base = 2 - s
            a_s, a_p, a_big, b_s, b_p, b_big = _side_ge(a_s, a_p, a_big, b_s, b_p, b_big, base + xi, one * 1)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_ge(a_s, a_p, a_big, b_s, b_p, b_big, base + yi, one * 2)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_ge(a_s, a_p, a_big, b_s, b_p, b_big, base + zi, one * 4)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_ge(a_s, a_p, a_big, b_s, b_p, b_big, base + wi, one * 8)
            k2 = _tpack(one * 2, a_big, b_big, a_p, b_p)
            # second dispentachoron
            m = (xi + yi) < (zi + wi)
            a_s = tl.where(m, xi + yi, zi + wi)
            a_p = tl.where(m, one * 12, one * 3)
            m = (xi + zi) < (yi + wi)
            b_s = tl.where(m, xi + zi, yi + wi)
            b_p = tl.where(m, one * 10, one * 5)
            m = (xi + wi) < (yi + zi)
            sc = tl.where(m, xi + wi, yi + zi)
            a_s, a_p, b_s, b_p = _two_le(a_s, a_p, b_s, b_p, sc, tl.where(m, one * 6, one * 9))
            a_big = one > 0
            b_big = one > 0
            base = 3 - s
            a_s, a_p, a_big, b_s, b_p, b_big = _side_le(a_s, a_p, a_big, b_s, b_p, b_big, base + xi, one * 14)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_le(a_s, a_p, a_big, b_s, b_p, b_big, base + yi, one * 13)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_le(a_s, a_p, a_big, b_s, b_p, b_big, base + zi, one * 11)
            a_s, a_p, a_big, b_s, b_p, b_big = _side_le(a_s, a_p, a_big, b_s, b_p, b_big, base + wi, one * 7)
            k3 = _tpack(one * 3, a_big, b_big, a_p, b_p)
            key = tl.where(s <= 1, k0, tl.where(s >= 3, k1, tl.where(s <= 2, k2, k3)))
        key = tl.where(msk, key, 0)
        xl = xb.to(tl.int32)
        yl = yb.to(tl.int32)
        zl = zb.to(tl.int32)
        wl = wb.to(tl.int32)
        poff = f * 256
        value = tl.zeros(xi.shape, tl.float64)
        for slot in tl.static_range(NSLOT):
            t = (key * NSLOT + slot) * D
            dx = dx0 - tl.load(DISP + t + 0)
            dy = dy0 - tl.load(DISP + t + 1)
            attn = 2 - dx * dx - dy * dy
            h = tl.load(PERM + poff + ((xl + tl.load(LAT + t + 0)) & 255), mask=msk, other=0)
            if D == 2:
                j = (h + yl + tl.load(LAT + t + 1)) & 255
                g = GRAD + (poff + j) * 2
                ext = tl.load(g, mask=msk, other=0.0) * dx + tl.load(g + 1, mask=msk, other=0.0) * dy
            elif D == 3:
                dz = dz0 - tl.load(DISP + t + 2)
                attn = attn - dz * dz
                h = tl.load(PERM + poff + ((h + yl + tl.load(LAT + t + 1)) & 255), mask=msk, other=0)
                j = (h + zl + tl.load(LAT + t + 2)) & 255
                g = GRAD + (poff + j) * 3
                ext = (tl.load(g, mask=msk, other=0.0) * dx + tl.load(g + 1, mask=msk, other=0.0) * dy
                       + tl.load(g + 2, mask=msk, other=0.0) * dz)
            else:
                dz = dz0 - tl.load(DISP + t + 2)
                dw = dw0 - tl.load(DISP + t + 3)
                attn = attn - dz * dz - dw * dw
                h = tl.load(PERM + poff + ((h + yl + tl.load(LAT + t + 1)) & 255), mask=msk, other=0)
                h = tl.load(PERM + poff + ((h + zl + tl.load(LAT + t + 2)) & 255), mask=msk, other=0)
                j = (h + wl + tl.load(LAT + t + 3)) & 255
                g = GRAD + (poff + j) * 4
                ext = (tl.load(g, mask=msk, other=0.0) * dx + tl.load(g + 1, mask=msk, other=0.0) * dy
                       + tl.load(g + 2, mask=msk, other=0.0) * dz + tl.load(g + 3, mask=msk, other=0.0) * dw)
            a2 = attn * attn
            value += tl.where(attn > 0, a2 * a2 * ext, 0.0)
        tl.store(OUT + offs, (value / NORM).to(tl.float32), mask=msk)


def _get_triton():
    return _simplex_kernel if triton is not None and triton_ready() else None


@functools.lru_cache(maxsize=16)
def _slot_tables_triton(dim, device):
    lat, disp = _slot_tables_host(dim)
    return (torch.as_tensor(lat.astype(np.int32), device=device),
            torch.as_tensor(disp, device=device, dtype=torch.float64),
            torch.tensor([_STRETCH[dim], _SQUISH[dim]], dtype=torch.float64, device=device))


def _run_triton(kernel, res_flat, fs, flip, perm_np, grad_np, shape, F, P, device):
    D = len(shape)
    perm = _upload(perm_np.astype(np.int32).reshape(-1), device)
    grad = _upload(grad_np.reshape(-1), device)
    lat, disp, const = _slot_tables_triton(D, device)
    n = list(shape[::-1]) + [1] * (4 - D)                 # sizes in noise-coordinate order (x first)
    if flip is not None:
        fl = torch.zeros((F, 4), dtype=torch.int8, device=device)
        fl[:, :D] = flip.flip(1).to(torch.int8)           # noise coordinate k is array axis D - 1 - k
    else:
        fl = perm                                         # unused
    total = F * P
    BLOCK = 256
    kernel[(triton.cdiv(total, BLOCK),)](
        res_flat, fs.to(torch.float64), fl, perm, grad, lat, disp, const, total, P, n[0], n[1], n[2], n[3],
        NORM=float(_NORM[D]), D=D, NSLOT=lat.shape[1],
        HAS_FLIP=flip is not None, BLOCK=BLOCK, enable_fp_fusion=False)


def _upload(x, device):
    t = torch.as_tensor(x)
    if torch.device(device).type == 'cuda':
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


def simplex_noise_batched(shape, scales, seeds, flip=None, device=None, out=None, backend=None):
    """OpenSimplex fields on the grid ``shape`` (D = 2, 3, 4), one per (scale, seed): (F, *shape) float32.

    Field ``f`` is ``OpenSimplex(seeds[f]).noiseDarray(*[arange(s) / scales[f] for s in reversed(shape)])``: array
    axis ``k`` is noise coordinate ``D - 1 - k`` (x is the last axis). ``seeds`` are integers on the host (any Python
    int, as opensimplex takes); ``scales`` may be a device tensor (it is not read back). ``flip`` (F, D) bool reverses
    a field along the axes where it is set (index ``t - 1 - i`` instead of ``i``), as flipping the array afterward
    would. No host sync: the permutation tables are built on the host and uploaded asynchronously. On CUDA with
    Triton the whole batch is one kernel; elsewhere (or with ``backend='torch'``) it runs as batched tensor ops.
    """
    shape = tuple(int(s) for s in shape)
    D = len(shape)
    if D not in _KEY:
        raise ValueError(f'OpenSimplex is defined for 2, 3, or 4 dimensions, not {D}')
    seeds = _seed_list(seeds)
    F = len(seeds)
    if device is None:
        device = scales.device if torch.is_tensor(scales) else torch.device('cpu')
    device = torch.device(device)
    dtype = torch.float32 if device.type == 'mps' else torch.float64     # MPS has no float64
    perm_np, grad_np = simplex_tables(seeds, D)
    if torch.is_tensor(scales):
        fs = scales.reshape(-1).to(device=device, dtype=dtype)
    else:
        fs = torch.as_tensor(np.asarray(scales, np.float64).reshape(-1)).to(dtype).to(device)
    if fs.numel() == 1 and F > 1:
        fs = fs.expand(F)
    if fs.numel() != F:
        raise ValueError(f'{fs.numel()} scales for {F} seeds')
    fs = fs.contiguous()
    P = int(np.prod(shape))
    if flip is not None:
        flip = torch.as_tensor(flip, device=device).reshape(F, D).bool()
    res = out if out is not None else torch.empty((F, *shape), dtype=torch.float32, device=device)
    res_flat = res.view(F * P)
    kernel = _get_triton() if (device.type == 'cuda' and backend != 'torch') else None
    if kernel is not None:
        _run_triton(kernel, res_flat, fs, flip, perm_np, grad_np, shape, F, P, device)
        return res
    perm = _upload(perm_np.reshape(-1), device)
    grad = _upload(grad_np.reshape(-1, D).astype(np.float32 if dtype == torch.float32 else np.float64), device)
    for start in range(0, F * P, CHUNK):
        n = min(CHUNK, F * P - start)
        i = torch.arange(start, start + n, device=device)
        fid = i // P
        p = i % P
        idx = []
        for k in range(D - 1, -1, -1):                # unravel, last axis fastest
            idx.append(p % shape[k])
            p = p // shape[k]
        idx = idx[::-1]                               # idx[k] = index along array axis k
        if flip is not None:
            idx = [torch.where(flip[fid, k], shape[k] - 1 - idx[k], idx[k]) for k in range(D)]
        f_s = fs[fid]
        c = [idx[D - 1 - k].to(dtype) / f_s for k in range(D)]     # noise coordinate k is array axis D - 1 - k
        res_flat[start:start + n] = _noise_points(c, fid, perm, grad, D).to(torch.float32)
    return res


def simplex_noise(shape, scale, seed, device=None, backend=None):
    """``OpenSimplex(seed).noiseDarray(*[arange(s) / scale for s in reversed(shape)])`` as a float32 tensor."""
    return simplex_noise_batched(shape, [scale], [seed], device=device, backend=backend)[0]
