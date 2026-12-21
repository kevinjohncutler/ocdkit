"""ocdkit.noise.simplex (OpenSimplex in PyTorch) against the opensimplex package. CUDA only."""
import numpy as np
import pytest
import torch

# Module-level skips: a pytestmark does not stop the imports below, and CI has neither CUDA nor opensimplex.
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)
pytest.importorskip("opensimplex")

from opensimplex import OpenSimplex  # noqa: E402
from opensimplex.internals import _init  # noqa: E402

from ocdkit.noise import simplex as sg  # noqa: E402

DEV = torch.device("cuda")
TOL = 1e-7          # float32 rounding of values in [-1, 1] (half an ulp near 1 is 6e-8)
SEEDS = [0, 1, 3, 2 ** 31 - 1, 123456789012345, 2 ** 63 - 1, 2 ** 64 + 5, -1, -987654321, -(2 ** 70)]
SCALES = [2.0, 2.5, 3.0, 7.3, 10.0, 33.3, 64.0, 200.0]
BACKENDS = ["triton", "torch"]


def _ref(shape, scale, seed):
    coords = [np.arange(s) / scale for s in shape[::-1]]
    return getattr(OpenSimplex(seed), f"noise{len(shape)}array")(*coords)


def _scales(vals):
    return torch.tensor(vals, dtype=torch.float64, device=DEV)


def test_permutation_matches_opensimplex():
    perm = sg._permutations(SEEDS)
    for s, p in zip(SEEDS, perm):
        ref, pg3 = _init(s)
        assert np.array_equal(ref, p), s
    _, g3 = sg.simplex_tables(SEEDS[:3], 3)
    for s, g in zip(SEEDS[:3], g3):
        _, pg3 = _init(s)
        from opensimplex.constants import GRADIENTS3
        assert np.array_equal(g, GRADIENTS3[pg3[:, None] + np.arange(3)])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(37, 53), (96, 64), (9, 17, 23), (24, 20, 16), (5, 6, 7, 8), (7, 4, 9, 5)])
def test_matches_opensimplex(shape, backend):
    """Every seed and scale in one batch, each field against its own opensimplex call."""
    pairs = [(s, f) for s in SEEDS for f in SCALES]
    if len(shape) == 4:
        pairs = pairs[::3]
    seeds, scales = zip(*pairs)
    got = sg.simplex_noise_batched(shape, _scales(scales), list(seeds), backend=backend).cpu().numpy()
    assert got.shape == (len(pairs), *shape) and got.dtype == np.float32
    for g, (seed, scale) in zip(got, pairs):
        np.testing.assert_allclose(g, _ref(shape, scale, seed), rtol=0, atol=TOL, err_msg=f"seed {seed} fs {scale}")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dim", [2, 3, 4])
def test_exact_ties(dim, backend):
    """Integer and half-integer coordinates put many points exactly on region boundaries; the vertex choice must
    break those ties as opensimplex does (3D and 4D OpenSimplex are not continuous there)."""
    shape = {2: (40, 40), 3: (16, 16, 16), 4: (6, 6, 6, 6)}[dim]
    scales = [1.0, 0.5, 2.0, 4.0]
    got = sg.simplex_noise_batched(shape, _scales(scales), [11] * 4, backend=backend).cpu().numpy()
    for g, scale in zip(got, scales):
        np.testing.assert_allclose(g, _ref(shape, scale, 11), rtol=0, atol=TOL)


def test_single_field_api_and_layout():
    shape = (31, 45)
    a = sg.simplex_noise(shape, 12.0, 5, device=DEV)
    assert a.shape == shape
    np.testing.assert_allclose(a.cpu().numpy(), _ref(shape, 12.0, 5), rtol=0, atol=TOL)
    # array axis k is noise coordinate D - 1 - k: the value at [i, j] is noise2(x=j / fs, y=i / fs)
    assert abs(float(a[3, 7]) - OpenSimplex(5).noise2(7 / 12.0, 3 / 12.0)) < TOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_batched_equals_single(backend):
    shape = (20, 24, 28)
    seeds = [4, 9, 2 ** 31 - 1]
    scales = [3.0, 17.5, 80.0]
    b = sg.simplex_noise_batched(shape, _scales(scales), seeds, backend=backend)
    for k in range(3):
        one = sg.simplex_noise(shape, scales[k], seeds[k], device=DEV, backend=backend)
        assert torch.equal(b[k], one)


@pytest.mark.parametrize("backend", BACKENDS)
def test_one_scale_for_all_seeds(backend):
    shape = (33, 40)
    seeds = [3, 4, 5, 6]
    a = sg.simplex_noise_batched(shape, [9.5], seeds, device=DEV, backend=backend)
    b = sg.simplex_noise_batched(shape, _scales([9.5] * 4), seeds, backend=backend)
    assert torch.equal(a, b)
    with pytest.raises(ValueError):
        sg.simplex_noise_batched(shape, [1.0, 2.0], seeds, device=DEV, backend=backend)


def test_backends_agree_and_deterministic():
    shape = (64, 64)
    scales = _scales([5.0, 50.0])
    a = sg.simplex_noise_batched(shape, scales, [1, 2])
    b = sg.simplex_noise_batched(shape, scales, [1, 2])
    c = sg.simplex_noise_batched(shape, scales, [1, 2], backend="torch")
    assert torch.equal(a, b)
    assert (a - c).abs().max() < TOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_flip(backend):
    shape = (12, 10, 14)
    flips = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=torch.bool, device=DEV)
    scales = _scales([4.0, 5.0, 6.0, 7.0])
    a = sg.simplex_noise_batched(shape, scales, [1, 2, 3, 4], flip=flips, backend=backend)
    b = sg.simplex_noise_batched(shape, scales, [1, 2, 3, 4], backend=backend)
    for k in range(4):
        dims = [d for d in range(3) if flips[k, d]]
        assert torch.equal(a[k], b[k].flip(dims) if dims else b[k])


def test_chunking():
    shape = (64, 64)
    old = sg.CHUNK
    try:
        sg.CHUNK = 1000                   # many chunks, each straddling field boundaries
        a = sg.simplex_noise_batched(shape, _scales([3.0, 9.0, 27.0]), [7, 8, 9], backend="torch")
    finally:
        sg.CHUNK = old
    b = sg.simplex_noise_batched(shape, _scales([3.0, 9.0, 27.0]), [7, 8, 9], backend="torch")
    assert torch.equal(a, b)


def test_bad_dim():
    with pytest.raises(ValueError):
        sg.simplex_noise((4, 4, 4, 4, 4), 3.0, 1, device=DEV)
