"""Geometric transformations — resizing, registration, shift application."""

from __future__ import annotations

import itertools
import math

from .imports import *
import dask
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as im_shift
from skimage.registration import phase_cross_correlation
from skimage.transform import resize as skimage_resize

from .convert import _as_float, safe_divide
from ..utils.gpu import torch_GPU


def resize_image(img0, Ly=None, Lx=None, rsz=None, interpolation=1, no_channels=False):
    """Resize an image array.

    Parameters
    ----------
    img0 : ndarray
        Image of shape ``(Y, X)``, ``(Y, X, C)``, or ``(Z, Y, X, C)``, or
        ``(Z, Y, X)`` with *no_channels*.
    Ly, Lx : int, optional
        Target spatial dimensions. If *None*, computed from *rsz*.
    rsz : float or sequence of float, optional
        Resize factor, or one each for Y and X. Used when *Ly* is *None*.
    interpolation : int
        0 for nearest-neighbor, 1 for bilinear.
    no_channels : bool
        If True, treat the last spatial dim as spatial (not channels).
    """
    if Ly is None and rsz is None:
        raise ValueError('must give size to resize to or factor to use for resizing')

    if Ly is None:
        if np.ndim(rsz) == 0:
            rsz = [rsz, rsz]
        if no_channels or img0.ndim == 2:
            Ly = int(img0.shape[-2] * rsz[-2])
            Lx = int(img0.shape[-1] * rsz[-1])
        else:
            Ly = int(img0.shape[-3] * rsz[-2])
            Lx = int(img0.shape[-2] * rsz[-1])

    order = interpolation
    if (img0.ndim > 2 and no_channels) or (img0.ndim == 4 and not no_channels):
        if no_channels:
            imgs = np.zeros((img0.shape[0], Ly, Lx), np.float32)
        else:
            imgs = np.zeros((img0.shape[0], Ly, Lx, img0.shape[-1]), np.float32)
        for i, img in enumerate(img0):
            imgs[i] = skimage_resize(img, imgs[i].shape, order=order, preserve_range=True).astype(np.float32)
    else:
        out_shape = (Ly, Lx) if img0.ndim == 2 else (Ly, Lx, img0.shape[-1])
        imgs = skimage_resize(img0, out_shape, order=order, preserve_range=True).astype(np.float32)
    return imgs


def shifts_to_slice(shifts, shape, pad=0):
    """Find the minimal crop box from a stack of registration shifts."""
    shifts = np.asarray(shifts, dtype=float)

    slices = []
    for dim in range(shifts.shape[1]):
        max_shift = shifts[:, dim].max()
        min_shift = shifts[:, dim].min()

        start = max(0, math.ceil(max_shift - pad))
        stop = min(shape[dim], math.floor(shape[dim] + min_shift + pad))
        slices.append(slice(start, stop))

    return tuple(slices)


def cross_reg(imstack, upsample_factor=100, normalization=None, reverse=False,
              localnorm=True, max_shift=50, order=1, moving_reference=False):
    """Find the shifts that align a time series (CPU, skimage).

    Returns one shift per frame in pixels, relative to the mean position. They are
    what :func:`shift_stack`, :func:`apply_shifts`, and :func:`scipy.ndimage.shift` take.
    """
    dim = imstack.ndim - 1  # spatial dims; assumes leading time axis
    shape = imstack.shape[-dim:]

    def prepare(frame):
        if localnorm:
            frame = _as_float(frame)
            # safe_divide takes a negative denominator for missing data. The sign does not matter here.
            frame = safe_divide(frame, np.abs(gaussian_filter(frame, sigma=1)))
        # skimage computes in the type of its input, and rounding in float32 can move a flat peak.
        return frame.astype(np.float64)

    images_to_register = map(prepare, imstack if not reverse else imstack[::-1])

    if moving_reference:
        shift_vectors = [[]] * len(imstack)

        for i, im in enumerate(images_to_register):
            if i == 0:
                ref = im
                shift_vectors[i] = np.zeros(dim)
            else:
                shift = phase_cross_correlation(
                    ref, im, upsample_factor=upsample_factor, normalization=normalization,
                )[0]

                if np.linalg.norm(shift) > max_shift:
                    shift = np.zeros_like(shift)

                shift_vectors[i] = shift
                ref = im_shift(im, shift, cval=np.mean(im), order=order)

    else:
        shift_vectors = [
            phase_cross_correlation(
                ref, im, upsample_factor=upsample_factor, normalization=normalization,
            )[0]
            for ref, im in itertools.pairwise(images_to_register)
        ]

    if not moving_reference:
        shift_vectors.insert(0, np.zeros(dim))

    shift_vectors = np.stack(shift_vectors)

    if reverse:
        shift_vectors = shift_vectors[::-1] * (-1 if not moving_reference else 1)

    if not moving_reference:
        shift_vectors = np.where(np.linalg.norm(shift_vectors, axis=1, keepdims=1) > max_shift, 0, shift_vectors)
        shift_vectors = np.cumsum(shift_vectors, axis=0)

    shift_vectors -= np.mean(shift_vectors, axis=0)

    return shift_vectors


def shift_stack(imstack, shift_vectors, order=1, cval=None, prefilter=True, mode='nearest'):
    """Shift each time slice of *imstack* according to a list of ND shifts.

    Uses dask to parallelize the per-frame scipy shifts.
    """
    imstack = imstack.astype(np.float32)
    shift_vectors = shift_vectors.astype(np.float32)

    ndim = imstack.ndim
    axes = tuple(range(-(ndim - 1), 0))
    cvals = np.nanmean(imstack, axis=axes) if cval is None else [cval] * len(shift_vectors)
    mode = mode if cval is None else 'constant'

    shifted_images = [
        dask.delayed(im_shift)(
            image, shift_vector, order=order, prefilter=prefilter, mode=mode, cval=cv,
        )
        for image, shift_vector, cv in zip(imstack, shift_vectors, cvals)
    ]

    shifted_images = dask.compute(*shifted_images)
    return np.stack(shifted_images, axis=0)


def gaussian_kernel(size: int, sigma: float, device=None):
    """Create a 2D Gaussian kernel with mean 0 on *device*."""
    if device is None:
        device = torch_GPU
    coords = torch.arange(size, device=device).float() - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g.outer(g)


def apply_gaussian_blur(image, kernel_size, sigma, device=None):
    """Apply a 2D Gaussian blur to *image* using reflection padding."""
    if device is None:
        device = torch_GPU
    kernel = gaussian_kernel(kernel_size, sigma, device).unsqueeze(0).unsqueeze(0)
    image = image.unsqueeze(0).unsqueeze(0)

    padding_size = kernel_size // 2
    image = F.pad(image, (padding_size, padding_size, padding_size, padding_size), mode='reflect')

    blurred = F.conv2d(image, kernel, padding=0)
    return blurred.squeeze(0).squeeze(0)


def phase_cross_correlation_GPU(image_stack, upsample_factor=10, normalization=None):
    """Find the shifts that align a time series of 2D images, on the device of the tensor.

    Returns one (y, x) shift per frame in pixels, relative to the mean position, with
    the sign of :func:`cross_reg`. Pass them to :func:`apply_shifts`. They are
    found to ``1 / upsample_factor`` of a pixel.
    """
    device = image_stack.device
    size = torch.tensor(image_stack.shape[1:], device=device)
    first = torch.zeros(1, 2, device=device)
    if len(image_stack) == 1:
        return first

    frames = torch.stack([
        safe_divide(i, apply_gaussian_blur(i, 9, 3, device=device).abs()) for i in image_stack.float()
    ])
    # The mean says nothing about position, and next to it the small differences around a peak
    # would be lost in rounding.
    frames -= frames.mean(dim=(1, 2), keepdim=True)
    blank = frames.std(dim=(1, 2)) < 1e-5

    image_fft = torch.fft.fft2(frames)
    cross_power_spectrum = image_fft[:-1] * image_fft[1:].conj()

    if normalization == 'phase':
        magnitude = torch.abs(cross_power_spectrum)
        cross_power_spectrum /= magnitude.clamp(min=100 * torch.finfo(magnitude.dtype).eps)

    # The highest pixel is the shift modulo the image size. Past the middle it stands for a
    # negative one.
    cross_corr = torch.fft.ifft2(cross_power_spectrum).real
    peaks = cross_corr.flatten(1).argmax(dim=1)
    shifts = torch.stack([peaks // size[1], peaks % size[1]], dim=1)
    shifts = torch.where(shifts > size // 2, shifts - size, shifts)

    # Evaluate the correlation at fractions of a pixel, only around each peak, with a matrix
    # product. Enlarging the whole correlation image takes upsample_factor ** 2 times its memory.
    reach = int(0.75 * upsample_factor)
    steps = torch.arange(-reach, reach + 1, device=device) / upsample_factor
    waves_y, waves_x = (
        torch.exp(2j * math.pi * (shifts[:, axis, None] + steps)[..., None] * torch.fft.fftfreq(n, device=device))
        for axis, n in enumerate(size.tolist())
    )
    peaks = (waves_y @ cross_power_spectrum @ waves_x.mT).real.flatten(1).argmax(dim=1)
    shifts = shifts + torch.stack([steps[peaks // len(steps)], steps[peaks % len(steps)]], dim=1)
    shifts[blank[:-1] | blank[1:]] = 0      # a blank frame matches equally well everywhere

    shifts = torch.cumsum(torch.cat([first, shifts]), dim=0)
    return shifts - shifts.mean(dim=0)


def _move(image, axis, pixels):
    """Move *image* along *axis* by whole pixels, with 0 coming in at the edge."""
    size = image.shape[axis]
    pixels = max(-size, min(size, pixels))
    return F.pad(image, (0, 0) * (image.ndim - 1 - axis) + (pixels, -pixels))


def apply_shifts(moving_images, shifts):
    """Shift each frame of a stack by its own distance in pixels, on the device of the tensor.

    The result is that of ``scipy.ndimage.shift(frame, shift, order=1, mode="grid-constant")``:
    linear interpolation, with 0 outside the frame. *shifts* has one row per frame, or is one
    shift for all frames.
    """
    images = _as_float(moving_images)
    shifts = torch.as_tensor(shifts).expand(len(images), images.ndim - 1)
    shifted_images = torch.empty_like(images)

    for i, shift in enumerate(shifts.tolist()):
        image = images[i]
        # One axis at a time, between two copies moved by whole pixels. Unlike with a sampling
        # grid, which is rounded to float32, a shift by whole pixels keeps every value.
        for axis, distance in enumerate(shift):
            whole, fraction = math.floor(distance), distance % 1
            moved = _move(image, axis, whole)
            image = torch.lerp(moved, _move(image, axis, whole + 1), fraction) if fraction else moved
        shifted_images[i] = image

    return shifted_images
