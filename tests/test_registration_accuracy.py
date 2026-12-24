"""Registration against known drifts and SciPy: shifts are in pixels and have the sign of
scipy.ndimage.shift on the CPU and on the GPU, and every aligned frame is written."""

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as scipy_shift
from skimage.registration import phase_cross_correlation
from skimage.transform import resize

from ocdkit.array import safe_divide
from ocdkit.array.transform import (
    apply_gaussian_blur, apply_shifts, cross_reg, phase_cross_correlation_GPU, resize_image, shift_stack,
    shifts_to_slice,
)

DEVICES = ["cpu"] + ["mps"] * torch.backends.mps.is_available() + ["cuda"] * torch.cuda.is_available()
STEPS = [(3, 0), (0, 3), (0, -3), (-3, 2), (5, -7), (-11, -4), (0, 0)]


def _spots(offset, background, shape=(150, 163)):
    """Gaussian spots inside the frame, moved by *offset*, which can be a fraction."""
    rng = np.random.default_rng(0)
    y, x = np.ogrid[:shape[0], :shape[1]]
    image = np.zeros(shape)
    for cy, cx in rng.uniform(48, np.array(shape) - 48, (15, 2)) + offset:
        image += rng.uniform(0.5, 1) * np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * rng.uniform(1.5, 3) ** 2))
    return np.where(image > 0.01, image, 0) + background


def _drifting(step, background=0.0, frames=4):
    """A stack whose content moves by *step* per frame, and the shifts that align it."""
    offsets = np.arange(frames)[:, None] * np.array(step, float)
    stack = np.stack([_spots(offset, background) for offset in offsets]).astype(np.float32)
    return stack, offsets.mean(0) - offsets


def _noisy_texture(step, frames=4):
    """A window moving over a larger scene, so that new content comes in at the edges."""
    rng = np.random.default_rng(1)
    scene = gaussian_filter(rng.random((300, 300)), 2)
    scene = (scene - scene.min()) / np.ptp(scene)
    stack = np.stack([scene[60 - y:240 - y, 60 - x:235 - x] for y, x in np.arange(frames)[:, None] * step])
    return np.maximum(stack + rng.normal(0, 0.03, stack.shape), 0).astype(np.float32)


@pytest.mark.parametrize("background", [0.0, 0.5])
class TestKnownDrift:
    @pytest.mark.parametrize("step", STEPS)
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("normalization", [None, "phase"])
    def test_whole_pixels(self, step, device, normalization, background):
        stack, expected = _drifting(step, background)
        gpu = phase_cross_correlation_GPU(torch.tensor(stack, device=device), normalization=normalization)
        assert gpu.device.type == device
        np.testing.assert_allclose(gpu.cpu().numpy(), expected, atol=1e-5)
        for localnorm in (False, True):
            cpu = cross_reg(stack, normalization=normalization, localnorm=localnorm)
            np.testing.assert_allclose(cpu, expected, atol=1e-5)

    @pytest.mark.parametrize("moving_reference", [False, True])
    def test_reverse_order(self, moving_reference, background):
        stack, expected = _drifting((3, -2), background)
        shifts = cross_reg(stack, reverse=True, moving_reference=moving_reference)
        np.testing.assert_allclose(shifts, expected, atol=0.02)

    @pytest.mark.parametrize("step", [(0.4, -1.3), (-2.25, 0.7), (6.5, 3.1)])
    @pytest.mark.parametrize("device", DEVICES)
    def test_fractions(self, step, device, background):
        stack, expected = _drifting(step, background)
        gpu = phase_cross_correlation_GPU(torch.tensor(stack, device=device), upsample_factor=50).cpu().numpy()
        np.testing.assert_allclose(gpu, expected, atol=0.1)
        np.testing.assert_allclose(cross_reg(stack, upsample_factor=50), expected, atol=0.1)

    @pytest.mark.parametrize("step", STEPS)
    @pytest.mark.parametrize("device", DEVICES)
    def test_aligned_frames_match(self, step, device, background):
        stack, _ = _drifting(step, background)
        x = torch.tensor(stack, device=device)
        shifts = phase_cross_correlation_GPU(x)
        aligned = apply_shifts(x, shifts).cpu().numpy()
        shifts = shifts.cpu().numpy()
        aligned = aligned[:, *shifts_to_slice(shifts, stack.shape[1:])]
        assert aligned[0].std() > 0.05
        np.testing.assert_allclose(aligned, np.broadcast_to(aligned[:1], aligned.shape), atol=1e-4)
        same = shift_stack(stack, cross_reg(stack))[:, *shifts_to_slice(shifts, stack.shape[1:])]
        np.testing.assert_allclose(aligned, same, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("normalization", [None, "phase"])
@pytest.mark.parametrize("step", [(5, -7), (-11, -4)])
def test_correlation_matches_skimage(step, normalization, device):
    stack = torch.tensor(_noisy_texture(step))
    # as float64: in float32, the rounding of skimage's own peak search differs between library versions by 0.02 pixels
    frames = [safe_divide(frame, apply_gaussian_blur(frame, 9, 3, device="cpu")).numpy().astype(np.float64) for frame in stack]
    for upsample_factor in (1, 10, 100):
        expected = [phase_cross_correlation(a, b, upsample_factor=upsample_factor, normalization=normalization)[0]
                    for a, b in zip(frames, frames[1:])]
        np.testing.assert_allclose(expected, np.broadcast_to(np.negative(step), (3, 2)), atol=0.75)
        shifts = phase_cross_correlation_GPU(stack.to(device), upsample_factor, normalization).cpu().numpy()
        np.testing.assert_allclose(np.diff(shifts, axis=0), expected, atol=1.5 / upsample_factor if upsample_factor > 1 else 1e-5)


class TestUnusualStacks:
    @pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "int32", "float16", "float64"])
    def test_types(self, dtype):
        stack, expected = _drifting((3, -2))
        stack = (stack * 100).astype(dtype)
        np.testing.assert_allclose(cross_reg(stack), expected, atol=1e-5)
        if dtype != "uint16":                           # not in every supported torch version
            np.testing.assert_allclose(phase_cross_correlation_GPU(torch.tensor(stack)), expected, atol=1e-5)

    @pytest.mark.parametrize("background", [0.0, 0.5])
    def test_negative_values(self, background):
        stack, expected = _drifting((3, -2), background)
        np.testing.assert_allclose(cross_reg(-stack), expected, atol=1e-5)
        np.testing.assert_allclose(phase_cross_correlation_GPU(torch.tensor(-stack)), expected, atol=1e-5)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("value", [0, 0.3, 1000])
    @pytest.mark.parametrize("normalization", [None, "phase"])
    def test_blank_frame_stays_in_place(self, device, value, normalization):
        stack, _ = _drifting((3, -2), frames=5)
        stack[2] = value
        shifts = phase_cross_correlation_GPU(torch.tensor(stack, device=device), normalization=normalization).cpu().numpy()
        np.testing.assert_allclose(np.diff(shifts, axis=0), [[-3, 2], [0, 0], [0, 0], [-3, 2]], atol=1e-5)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("frames", [1, 2, 12])
    def test_number_of_frames(self, device, frames):
        stack, expected = _drifting((1, 2), frames=frames)
        shifts = phase_cross_correlation_GPU(torch.tensor(stack, device=device)).cpu().numpy()
        np.testing.assert_allclose(shifts, expected, atol=1e-5)
        np.testing.assert_allclose(cross_reg(stack), expected, atol=1e-5)

    def test_volumes(self):
        stack = np.zeros((4, 40, 44, 48))
        for i, volume in enumerate(stack):
            volume[10 + i:25 + i, 20 - 2 * i:35 - 2 * i, 15:35] = np.random.default_rng(1).random((15, 15, 20))
        expected = (np.arange(4) - 1.5)[:, None] * [-1, 2, 0]
        for localnorm in (False, True):
            np.testing.assert_allclose(cross_reg(stack, localnorm=localnorm), expected, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
class TestApplyShifts:
    @pytest.mark.parametrize("shape", [(64, 48), (33, 70), (7, 20, 21)])
    def test_matches_scipy(self, shape, device):
        rng = np.random.default_rng(2)
        dims = len(shape)
        # distinct, repeated, zero, whole, and past both ends
        shifts = np.concatenate([rng.uniform(-6, 6, (3, dims)), np.zeros((2, dims)), [[2] * dims] * 2, [[-3] * dims],
                                 [[1.5] + [0] * (dims - 1)], [[200] * dims], [[-200.5] * dims]])
        shifts = np.concatenate([shifts, shifts[::-1]]).astype(np.float32)
        stack = (rng.random((len(shifts), *shape)) * 1000).astype(np.float32)
        out = apply_shifts(torch.tensor(stack, device=device), torch.tensor(shifts, device=device))
        expected = [scipy_shift(frame.astype(float), shift, order=1, mode="grid-constant") for frame, shift in zip(stack, shifts)]
        assert out.device.type == device
        np.testing.assert_allclose(out.cpu().numpy(), np.stack(expected), atol=1e-3)

    def test_zero_shift_changes_nothing(self, device):
        stack = np.random.default_rng(3).random((4, 700, 300)).astype(np.float32)
        stack[0, 5, 5] = np.nan
        for frames in (stack, np.arange(1, 4, dtype=np.float32)[:, None, None] * np.ones((3, 8, 8), np.float32)):
            x = torch.tensor(frames, device=device)
            np.testing.assert_array_equal(apply_shifts(x, torch.zeros(len(x), 2, device=device)).cpu().numpy(), frames)

    @pytest.mark.parametrize("dtype", ["uint8", "int16", "int32", "float16", "float64"])
    def test_types(self, dtype, device):
        if device == "mps" and dtype == "float64":
            pytest.skip("no 64-bit floating point on Apple GPUs")
        image = np.random.default_rng(4).integers(0, 200, (2, 30, 31)).astype(dtype)
        shifts = np.array([[1.25, -2.5], [0, 3]])
        out = apply_shifts(torch.tensor(image, device=device), shifts).cpu().numpy()        # also takes the array of cross_reg
        expected = [scipy_shift(frame.astype(float), shift, order=1, mode="grid-constant") for frame, shift in zip(image, shifts)]
        np.testing.assert_allclose(out, np.stack(expected), atol=1e-3)

    def test_gradient_of_the_images(self, device):
        x = torch.rand(2, 10, 12, device=device, requires_grad=True)
        apply_shifts(x, torch.tensor([[0, 0], [2.5, 0]])).sum().backward()
        expected = torch.ones(2, 10, 12)                # row 7 is read with half its weight, rows 8 and 9 are cut off
        expected[1, 7], expected[1, 8:] = 0.5, 0
        torch.testing.assert_close(x.grad.cpu(), expected)

    def test_one_shift_for_all_frames(self, device):
        stack = torch.rand(3, 20, 20, device=device)
        one = torch.tensor([2.0, -1.5], device=device)
        torch.testing.assert_close(apply_shifts(stack, one), apply_shifts(stack, one.repeat(3, 1)))


class TestResizeImage:
    @pytest.mark.parametrize("rsz", [0.5, (0.5, 0.5), [0.5, 0.5], np.array([0.5, 0.5]), np.float32(0.5), (2, 1.5)])
    def test_factors(self, rsz):
        image = np.random.default_rng(5).random((20, 24, 3)).astype(np.float32)
        fy, fx = np.broadcast_to(rsz, 2)
        size = int(20 * fy), int(24 * fx)
        plane = resize(image[..., 0], size, order=1, preserve_range=True).astype(np.float32)
        np.testing.assert_allclose(resize_image(image[..., 0], rsz=rsz), plane, atol=1e-6)
        np.testing.assert_allclose(resize_image(image[..., 0], rsz=rsz, no_channels=True), plane, atol=1e-6)
        out = resize_image(image, rsz=rsz)                                      # Y, X, C
        assert out.shape == (*size, 3)
        np.testing.assert_allclose(out[..., 0], plane, atol=1e-6)
        out = resize_image(np.stack([image, image]), rsz=rsz)                   # Z, Y, X, C
        assert out.shape == (2, *size, 3)
        np.testing.assert_allclose(out[1, ..., 0], plane, atol=1e-6)
        out = resize_image(np.moveaxis(image, -1, 0), rsz=rsz, no_channels=True)        # Z, Y, X
        assert out.shape == (3, *size)
        np.testing.assert_allclose(out[0], plane, atol=1e-6)
