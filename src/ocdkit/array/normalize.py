"""Normalization and contrast adjustment functions."""

from .imports import *
from .convert import _as_float, get_module, is_integer, rescale, safe_divide, to_16_bit

from ..utils.gpu import torch_GPU


def torch_norm(a, dim=0, keepdim=False):
    """Compute vector magnitude along *dim*.

    Works on numpy arrays and torch tensors. For torch, avoids
    intermediate allocations and supports autograd.
    """
    module = get_module(a)
    if module == np:
        return np.sqrt(np.sum(a**2, axis=dim, keepdims=keepdim))
    norm_sq = (a * a).sum(dim=dim, keepdim=keepdim)
    return norm_sq.sqrt_() if not norm_sq.requires_grad else norm_sq.sqrt()


def _quantile(Y, q, axis=None):
    """``quantile`` over all values (or *axis*) for arrays and tensors of any size.

    Above 16 million values many torch versions sort everything and then refuse, which
    on the CPU wastes most of a minute. NumPy has no limit and does not need a full sort.
    """
    if get_module(Y) == np:
        return np.quantile(Y, q, axis=axis)
    large = Y.numel() > 16e6
    if not large or Y.device.type != "cpu":
        try:
            return torch.quantile(Y, q) if axis is None else torch.quantile(Y, q, dim=axis)
        except RuntimeError:                                # too large, or out of GPU memory
            if not large:
                raise
    values = np.quantile(Y.detach().cpu().numpy(), q.cpu().double().numpy(), axis=axis)
    return torch.as_tensor(values, dtype=Y.dtype, device=Y.device)


def normalize99(Y, lower=0.01, upper=99.99, contrast_limits=None, dim=None, **kwargs):
    """Clip to percentile range and rescale to [0, 1].

    Works on numpy arrays and torch tensors.

    Parameters
    ----------
    Y : array or tensor
        Input data of any real type.
    lower : float
        Lower percentile (0-100).
    upper : float
        Upper percentile (0-100).
    contrast_limits : tuple of float, optional
        Explicit (low, high) values instead of computing from percentiles.
    dim : int, optional
        Normalize each index of this dimension on its own, such as each
        channel. Negative dimensions count from the end.
    """
    module = get_module(Y)
    if module == torch or not is_integer(Y):        # NumPy has exact quantiles of integers
        Y = _as_float(Y)

    if contrast_limits is None:
        quantiles = np.array([lower, upper]) / 100
        if module == torch:
            quantiles = torch.tensor(quantiles, dtype=Y.dtype, device=Y.device)

        if dim is not None:
            rows = module.moveaxis(Y, dim, 0).reshape(Y.shape[dim], -1)
            shape = [1] * Y.ndim
            shape[dim] = Y.shape[dim]
            lower_val, upper_val = _quantile(rows, quantiles, axis=-1).reshape(2, *shape)
        else:
            lower_val, upper_val = _quantile(Y, quantiles)
    else:
        if module == np:
            contrast_limits = np.array(contrast_limits)
        elif module == torch:
            contrast_limits = torch.as_tensor(contrast_limits, dtype=Y.dtype, device=Y.device)
        lower_val, upper_val = contrast_limits

    return module.clip(safe_divide(Y - lower_val, upper_val - lower_val), 0, 1)


def normalize_field(mu, cutoff=0, **kwargs):
    """Normalize all nonzero field vectors to unit magnitude.

    Works on numpy arrays and torch tensors (auto-detected).

    Parameters
    ----------
    mu : array or tensor
        Vector field, shape ``(D, *spatial)``.
    cutoff : float
        Vectors with magnitude below this are left unchanged.
    """
    module = get_module(mu)
    if module == torch:
        mag = torch_norm(mu, dim=0)
        return torch.where(mag > cutoff, mu / mag, mu)
    mag = np.sqrt(np.nansum(mu**2, axis=0))
    valid = mag > cutoff
    return np.where(valid, mu / np.where(valid, mag, 1.0), mu)


def quantile_rescale(Y, lower=0.0001, upper=0.9999, contrast_limits=None, bins=None):
    """Sort-based quantile rescale to [0, 1].

    Slower than ``normalize99`` for large arrays (mergesort cost), but the
    explicit sort lets the caller plug in a different quantile estimator
    later. Numpy only for now.
    """
    sorted_array = np.sort(Y.flatten(), kind="mergesort")
    lower_idx = int(lower * (len(sorted_array) - 1))
    upper_idx = int(upper * (len(sorted_array) - 1))
    lower_val, upper_val = _as_float(sorted_array[[lower_idx, upper_idx]])
    r = safe_divide(_as_float(Y) - lower_val, upper_val - lower_val)
    r[r < 0] = 0
    r[r > 1] = 1
    return r


def normalize99_hist(Y, lower=0.01, upper=99.99, contrast_limits=None, bins=None):
    """The same as :func:`normalize99`, kept for code that calls it by this name.

    Percentiles estimated from a histogram are useless when one hot pixel
    stretches its range, so these are exact. *bins* has no effect.
    """
    return normalize99(Y, lower=lower, upper=upper, contrast_limits=contrast_limits)


def qnorm(
    Y,
    nbins=100,
    bw_method=2,
    density_cutoff=None,
    density_quantile=(0.001, 0.999),
    debug=False,
    dx=None,
    log=False,
    eps=1,
):
    """Density-based quantile normalization.

    Bins the histogram, fits a symmetric KDE to the density of the histogram
    counts, and rescales the range where density exceeds *density_cutoff* to
    [0, 1], clipping what is outside. Useful when the brightness distribution
    has a heavy tail and a simple percentile clip is too aggressive. *dx* takes
    every dx-th pixel of the last two axes for the histogram. Numpy only for now.
    """
    import fastremap
    from scipy.stats import gaussian_kde

    if Y.dtype not in (np.uint8, np.uint16, np.uint32, np.uint64):
        Y = to_16_bit(Y)
    X = Y if dx is None else Y[..., ::dx, ::dx]

    # Bin counts. Hot pixels further out than the whole range of the others are left out:
    # stretching the bins to them would put all others into one bin.
    unique_values, counts = fastremap.unique(X, return_counts=True)
    ranks = np.searchsorted(np.cumsum(counts), [1e-4 * X.size, (1 - 1e-4) * X.size])
    vmin, vmax = unique_values[ranks].astype(float)
    if vmax > vmin:
        near = np.abs(unique_values - (vmin + vmax) / 2) <= 1.5 * (vmax - vmin)
        unique_values, counts = unique_values[near], counts[near]
    bin_edges = np.linspace(unique_values.min(), unique_values.max(), nbins + 1)
    bin_indices = np.digitize(unique_values, bin_edges) - 1
    binned_counts = np.bincount(bin_indices, weights=counts, minlength=nbins)
    bin_start = bin_edges[:-1]
    binned_counts = binned_counts[:-1]

    sel = binned_counts > 0
    counts_sel = binned_counts[sel]
    unique_sel = bin_start[sel]
    x = np.arange(len(counts_sel))
    y = np.log(counts_sel + eps) if log else counts_sel

    # A few gray levels, or equally common ones, lie on one line and have no density. The
    # limits then stay at the percentiles found above, which are those of normalize99.
    d = imin = imax = None
    points = np.vstack([x, y])
    if len(x) > 2 and np.linalg.matrix_rank(np.cov(points)) == 2:
        # symmetric KDE density
        kde = gaussian_kde(points, bw_method=bw_method)
        density = kde(points)
        inverted_kde = gaussian_kde(np.vstack([-x, y]), bw_method=bw_method)
        inverted_density = inverted_kde(np.vstack([-x, y]))
        d = rescale((density + inverted_density) / 2)

        if not isinstance(density_quantile, (list, tuple)):
            density_quantile = (density_quantile, density_quantile)

        if density_cutoff is None:
            density_cutoff = np.quantile(d, density_quantile)
        elif not isinstance(density_cutoff, (list, tuple)):
            density_cutoff = (density_cutoff, density_cutoff)

        imin = np.argwhere(d >= density_cutoff[0])[0][0]
        imax = np.argwhere(d >= density_cutoff[1])[-1][0]
        if imax > imin:
            vmin, vmax = unique_sel[imin], unique_sel[imax]

    r = np.clip(safe_divide(_as_float(Y) - float(vmin), float(vmax - vmin)), 0, 1)

    if debug:
        return r, x, y, d, imin, imax, vmin, vmax
    return r


def localnormalize(im, sigma1=2, sigma2=20):
    """Local mean/std normalization via Gaussian blurs.

    Works on numpy and torch (auto-dispatched). For torch, uses
    ``torchvision.transforms.functional.gaussian_blur``; for numpy uses
    ``scipy.ndimage.gaussian_filter``.
    """
    module = get_module(im)
    if module == torch:
        import torchvision.transforms.functional as TF

        def blur(x, sigma):
            size = round(sigma * 6)
            size += size % 2 == 0
            planes = x.reshape(1, -1, *x.shape[-2:])        # any number of leading axes
            # One axis at a time: the CPU needs memory for every kernel element at every pixel,
            # which for a 121 x 121 kernel is 245 GB for a 2048 x 2048 image.
            for kernel in ([size, 1], [1, size]):
                planes = TF.gaussian_blur(planes, kernel, sigma)
            return planes.reshape(x.shape)
    else:
        from scipy.ndimage import gaussian_filter as blur

    im = normalize99(im)
    num = im - blur(im, sigma1)
    den = module.sqrt(blur(num * num, sigma2))
    # Flat areas have no contrast to divide by. What a float32 blur leaves there is rounding,
    # about 1e-7, so a larger constant keeps them flat and neutral.
    return normalize99(num / (den + 1e-6))


# Backward-compat alias
localnormalize_GPU = localnormalize


def pnormalize(Y, p_min=-1, p_max=10):
    """Power-mean normalization to [0, 1].

    Uses ``L^p`` norms with negative *p_min* (approximating min) and positive
    *p_max* (approximating max) as soft min/max estimators. Works on numpy
    and torch (auto-dispatched).
    """
    module = get_module(Y)
    lower_val = (module.abs(Y * 1.0) ** p_min).sum() ** (1.0 / p_min)
    upper_val = (module.abs(Y * 1.0) ** p_max).sum() ** (1.0 / p_max)
    return module.clip(safe_divide(Y - lower_val, upper_val - lower_val), 0, 1)


def normalize_image(
    im,
    mask,
    target=0.5,
    foreground=False,
    iterations=1,
    scale=1,
    channel_axis=0,
    per_channel=True,
):
    """Mask-aware gamma normalization to push masked region mean to *target*.

    Numpy implementation. Optionally erodes the mask before computing the
    target mean to avoid edge contamination.
    """
    from scipy.ndimage import binary_erosion
    try:
        import numexpr as ne
    except Exception:  # pragma: no cover
        ne = None

    im = im.astype("float32") * scale
    im_min = im.min()
    im_max = im.max()
    if ne is None:
        im = (im - im_min) / (im_max - im_min)
    else:
        ne.evaluate("(im - im_min) / (im_max - im_min)", out=im)

    if im.ndim > 2:
        im = np.moveaxis(im, channel_axis, -1)
    else:
        im = np.expand_dims(im, axis=-1)

    if not isinstance(mask, list):
        mask = np.expand_dims(mask, axis=-1)
        mask = np.broadcast_to(mask, im.shape)

    bin0 = mask > 0 if foreground else mask == 0
    if iterations > 0:
        structure = np.ones((3,) * (im.ndim - 1) + (1,))
        structure[1, ...] = 0
        bin0 = binary_erosion(bin0, structure=structure, iterations=iterations)

    masked_im = im.copy()
    masked_im[~bin0] = np.nan
    source_target = np.nanmean(masked_im, axis=tuple(range(im.ndim - 1)) if per_channel else None)
    source_target = source_target.astype("float32")
    target = np.array(target).astype("float32")
    if ne is None:
        im = im ** (np.log(target) / np.log(source_target))
    else:
        ne.evaluate("im ** (log(target) / log(source_target))", out=im)
    return np.moveaxis(im, -1, channel_axis).squeeze()


def adjust_contrast_masked(
    img,
    masks,
    r_target=1.10,
    plo=0.01,
    phi=99.99,
    clip_output=True,
):
    """Mask-aware percentile-clip + gamma to hit a target fg/bg ratio.

    Returns ``(adjusted, gamma, (lo, hi))``. Numpy only.
    """
    x = np.asarray(img, dtype=np.float32)
    m = np.asarray(masks).astype(bool)
    bg = ~m
    fg = m

    if fg.sum() == 0 or bg.sum() == 0:
        return x.copy(), 1.0, (float(np.min(x)), float(np.max(x)))

    a = np.percentile(x[bg], plo)
    b = np.percentile(x[fg], phi)
    if not np.isfinite(a) or not np.isfinite(b) or b <= a:
        a = float(np.min(x))
        b = float(np.max(x))

    if not np.isfinite(b - a) or b <= a:
        return x.copy(), 1.0, (float(a), float(b))

    j = (x - a) / (b - a)
    j = np.clip(j, 0.0, 1.0)

    m_fg = float(j[fg].mean())
    m_bg = float(j[bg].mean() + 1e-12)
    r = m_fg / m_bg

    if (r >= 1.0 and r_target < 1.0) or (r <= 1.0 and r_target > 1.0):  # pragma: no cover
        return j.copy(), 1.0, (a, b)

    if abs(np.log(max(r, 1e-12))) < 1e-8 or abs((r - r_target) / max(r_target, 1e-12)) < 1e-3:  # pragma: no cover
        y = j
        gamma = 1.0
    else:
        gamma = float(np.log(max(r_target, 1e-12)) / np.log(max(r, 1e-12)))
        gamma = float(np.clip(gamma, 0.2, 5.0))
        y = np.power(j, gamma)

    if clip_output:
        y = np.clip(y, 0.0, 1.0)

    return y.astype(np.float32), gamma, (float(a), float(b))


def gamma_normalize(
    im,
    mask,
    target=0.5,
    scale=1.0,
    foreground=True,
    iterations=0,
    per_channel=True,
    channel_axis=-1,
):
    """Torch (GPU-accelerated) variant of :func:`normalize_image`.

    Uses ``ocdkit.gpu.torch_GPU`` for the device. *target* is one number or
    one per channel, and *mask* has the spatial axes of *im* or all of them.
    """
    from scipy.ndimage import binary_erosion

    device = torch_GPU
    im = rescale(im) * scale
    mask = np.asarray(mask)
    if im.ndim > 2:
        im = np.moveaxis(im, channel_axis, -1)
        if mask.ndim == im.ndim:
            mask = np.moveaxis(mask, channel_axis, -1)
    else:
        im = np.expand_dims(im, axis=-1)
    if mask.ndim < im.ndim:
        mask = np.expand_dims(mask, axis=-1)

    bin0 = mask > 0 if foreground else mask == 0
    if iterations > 0:
        structure = np.ones((3,) * (im.ndim - 1) + (1,))
        structure[1, ...] = 0
        bin0 = binary_erosion(bin0, structure=structure, iterations=iterations)

    im = torch.from_numpy(im).float().to(device)
    masked_im = im.masked_fill(~torch.from_numpy(bin0).to(device), float("nan"))
    source_target = torch.nanmean(masked_im, dim=tuple(range(im.ndim - 1)) if per_channel else None)
    target = torch.as_tensor(target, dtype=im.dtype, device=device)
    im **= (torch.log(target) / torch.log(source_target))

    return torch.movedim(im, -1, channel_axis).squeeze().cpu().numpy()
