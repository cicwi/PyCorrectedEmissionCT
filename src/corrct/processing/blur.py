"""
Detector blur estimation and noise decorrelation routines.

In indirect X-ray detectors, the light spreads in the scintillator after the photon noise has been generated. The noise of
neighboring pixels is then correlated, and its auto-correlation reveals the shape of the blur. The functions in this module
estimate the blur kernel from repeated static frames, and deconvolve it from the images.

The method is described in:

A. Graas and F. Lucka, "Scintillator decorrelation for self-supervised x-ray radiograph denoising",
Meas. Sci. Technol. 36 (2025) 065415. https://doi.org/10.1088/1361-6501/addc06

@author: Nicola VIGANÒ, CEA-IRIG, Grenoble, France
"""

from collections.abc import Iterator, Sequence
from typing import Literal
from warnings import warn

import numpy as np
import scipy.fft as spfft
from numpy.typing import NDArray

# Negative fraction of the noise power spectrum, above which the auto-correlation is considered unreliable
MAX_CLIPPED_FRACTION = 0.02
# Amplification of the highest frequencies, above which the deconvolution is considered unstable
MAX_DECONVOLUTION_GAIN = 100.0


def _to_images_last(data: NDArray, axes: int | Sequence[int]) -> tuple[NDArray, tuple[int, ...]]:
    """Move the detector axes to the end, and return their original position."""
    axes = tuple(int(ax) for ax in np.array(axes, ndmin=1))
    if not 0 < len(axes) <= data.ndim:
        raise ValueError(
            f"The number of detector axes ({len(axes)}) should be between 1 and the data dimensions ({data.ndim})"
        )
    return np.moveaxis(data, axes, range(-len(axes), 0)), axes


def _expand_per_axis(value: int | Sequence[int], num_axes: int, name: str) -> list[int]:
    """Expand a scalar to all the detector axes, and check that it is not negative."""
    values = [int(val) for val in np.array(value, ndmin=1)]
    if len(values) == 1:
        values = values * num_axes
    if len(values) != num_axes or min(values) < 0:
        raise ValueError(
            f"`{name}` should be one non-negative integer, or one per detector axis (#{num_axes}). Given: {value}"
        )
    return values


def _inds_around_origin(half_widths: Sequence[int]) -> tuple[NDArray, ...]:
    """Return the indices of a centered window, in an array that has its origin in the first element."""
    return np.ix_(*[np.arange(-hw, hw + 1) for hw in half_widths])


def _rfftn_centered(window: NDArray, fft_shape: Sequence[int]) -> NDArray:
    """Compute the Fourier transform of a centered window with odd sizes, after embedding it in a larger grid."""
    grid = np.zeros(fft_shape)
    grid[_inds_around_origin([size // 2 for size in window.shape])] = window
    return spfft.rfftn(grid)


def _check_centered_window(window: NDArray, name: str) -> NDArray:
    """Convert to double precision, and check that the window has a central element and only finite values."""
    window = np.asarray(window, dtype=np.float64)
    if window.ndim == 0 or any(size % 2 == 0 for size in window.shape):
        raise ValueError(f"The {name} should have an odd size along each axis. Its shape is: {window.shape}")
    if not np.all(np.isfinite(window)):
        raise ValueError(f"The {name} contains non-finite values")
    return window


def _find_valid_pixels(frames: NDArray, mask: NDArray | None) -> NDArray:
    """Find the pixels that are finite in all the frames, not constant, and not excluded by the mask."""
    # The raw frames should be used, because the flux normalization makes the constant pixels fluctuate
    frames_min, frames_max = frames.min(axis=0), frames.max(axis=0)
    valid = np.isfinite(frames_min) & np.isfinite(frames_max) & (frames_min < frames_max)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != valid.shape:
            raise ValueError(f"The shape of the mask {mask.shape} should be the same as the frames {valid.shape}")
        valid &= mask
    return valid


def _iterate_noise_images(frames: NDArray, valid: NDArray, scales: NDArray, stride: int | None) -> Iterator[NDArray]:
    """Iterate over the differences between scaled frames, or between the frames and their mean if `stride` is None."""
    # The conversion to floating point comes first, because unsigned integers cannot be subtracted
    dtype = np.result_type(frames.dtype, np.float32)

    def get_frame(ind: int) -> NDArray:
        return np.where(valid, frames[ind], 0).astype(dtype) * dtype.type(scales[ind])

    if stride is not None:
        for ind in range(len(frames) - stride):
            yield get_frame(ind + stride) - get_frame(ind)
    else:
        mean_frame = np.zeros(valid.shape)
        for ind in range(len(frames)):
            mean_frame += get_frame(ind) / len(frames)
        for ind in range(len(frames)):
            yield get_frame(ind) - mean_frame.astype(dtype)


def compute_noise_autocorrelation(
    frames: NDArray,
    window_size: int | Sequence[int] = 6,
    axes: int | Sequence[int] = (-2, -1),
    method: Literal["difference", "mean"] = "difference",
    stride: int = 1,
    normalize_flux: bool = True,
    mask: NDArray | None = None,
    workers: int | None = None,
) -> NDArray:
    """
    Compute the spatial auto-correlation of the noise, from repeated frames of a static scene.

    It implements the steps 1 to 3 of Algorithm 1 in [1]_, with FFTs. The signal is removed from the frames, and each pixel is
    normalized by its temporal standard deviation. Pixels that are constant or non-finite in any frame are ignored.

    Parameters
    ----------
    frames : NDArray
        Stack of frames of the same static scene. Flat fields are preferred, because they are smooth and have high counts.
        They should be neither flat-field corrected nor linearized (-log), but the dark should be subtracted when using
        `normalize_flux`. A few tens of frames are recommended.
    window_size : int | Sequence[int], optional
        The largest lag to compute, in pixels. It can be different for each detector axis. The default is 6.
        It should be twice the half-width of the blur kernel.
    axes : int | Sequence[int], optional
        The detector axes. The remaining axis is the one of the frames. The default is (-2, -1).
        For 1D detectors, it should be a single axis.
    method : Literal["difference", "mean"], optional
        How to remove the signal. The option "difference" subtracts pairs of frames, and it is robust against slow drifts.
        The option "mean" subtracts the mean of all the frames, and it requires a stable signal. The default is "difference".
    stride : int, optional
        Distance between the subtracted frames, when `method` is "difference". It should be increased if the noise of
        consecutive frames is correlated (e.g., detector lag). The default is 1.
    normalize_flux : bool, optional
        Whether to scale the frames to the same mean intensity. Changes of the incoming flux between frames would otherwise
        correlate all the pixels. The default is True.
    mask : NDArray | None, optional
        Mask of the pixels to use, with the shape of one frame (e.g., for excluding saturated regions). The default is None.
    workers : int | None, optional
        Number of threads used by the FFTs. The default is None, which means one.

    Returns
    -------
    NDArray
        The auto-correlation, with size `2 * window_size + 1` along each detector axis. The central value is 1.

    Raises
    ------
    ValueError
        In case of too few frames or valid pixels, wrong shapes, or images that are too small for the requested lags.

    References
    ----------
    .. [1] A. Graas and F. Lucka, "Scintillator decorrelation for self-supervised x-ray radiograph denoising",
       Meas. Sci. Technol. 36 (2025) 065415. https://doi.org/10.1088/1361-6501/addc06
    """
    frames, axes = _to_images_last(np.asarray(frames), axes)
    if frames.ndim != len(axes) + 1:
        raise ValueError(f"Expected {len(axes)} detector axes and one axis for the frames, but the data is {frames.ndim}D")
    num_frames, *img_shape = frames.shape
    img_axes = tuple(range(1, frames.ndim))

    lags = _expand_per_axis(window_size, len(axes), "window_size")
    if any(2 * lag + 1 >= size for lag, size in zip(lags, img_shape)):
        raise ValueError(f"The lag window {[2 * lag + 1 for lag in lags]} should be smaller than the image {img_shape}")

    if method not in ("difference", "mean"):
        raise ValueError(f"Unknown method: '{method}'. Options are: 'difference' | 'mean'")
    if stride < 1:
        raise ValueError(f"`stride` should be at least 1. Given: {stride}")
    min_frames = stride + 2 if method == "difference" else 3
    if num_frames < min_frames:
        raise ValueError(f"At least {min_frames} frames are needed, but only {num_frames} were given")

    valid = _find_valid_pixels(frames, mask)
    window_size = int(np.prod([2 * lag + 1 for lag in lags]))
    if np.count_nonzero(valid) <= window_size:
        raise ValueError(f"Not enough valid pixels ({np.count_nonzero(valid)}) for {window_size} lags")

    scales = np.ones(num_frames)
    if normalize_flux:
        fluxes = np.mean(frames, axis=img_axes, dtype=np.float64, where=valid)
        if np.any(fluxes <= 0):
            raise ValueError("The mean intensity of each frame should be positive, when using `normalize_flux`")
        scales = fluxes.mean() / fluxes

    # They are computed on the fly, one at a time, to limit the memory usage
    noise_args = (frames, valid, scales, stride if method == "difference" else None)

    # The noise images have zero mean, by construction. The number of images simplifies in the final normalization.
    sum_squares = np.zeros(img_shape)
    for noise in _iterate_noise_images(*noise_args):
        sum_squares += noise**2
    valid &= sum_squares > 0
    inv_std = np.zeros(img_shape, dtype=np.result_type(frames.dtype, np.float32))
    inv_std[valid] = 1 / np.sqrt(sum_squares[valid])

    # Wiener-Khinchin theorem, with enough zero-padding to avoid correlating opposite borders
    fft_shape = [spfft.next_fast_len(size + lag, real=True) for size, lag in zip(img_shape, lags)]
    power_spectrum = np.zeros([*fft_shape[:-1], fft_shape[-1] // 2 + 1])
    for noise in _iterate_noise_images(*noise_args):
        noise_f = spfft.rfftn(noise * inv_std, s=fft_shape, workers=workers)
        power_spectrum += noise_f.real**2 + noise_f.imag**2
    mask_f = spfft.rfftn(valid.astype(np.float64), s=fft_shape, workers=workers)

    window = _inds_around_origin(lags)
    autocorr = spfft.irfftn(power_spectrum, s=fft_shape, workers=workers)[window]
    num_pairs = np.round(spfft.irfftn(mask_f.real**2 + mask_f.imag**2, s=fft_shape, workers=workers)[window])
    if np.any(num_pairs < 1):
        raise ValueError("The valid pixels do not cover all the requested lags")
    autocorr /= num_pairs

    if normalize_flux:
        # Fixing the mean of the frames subtracts the same small value from all lags: sum(autocorr) / num_pixels
        autocorr += autocorr.sum() / (np.count_nonzero(valid) - window_size)

    autocorr = (autocorr + np.flip(autocorr)) / 2
    return autocorr / autocorr[tuple(lags)]


def compute_blur_kernel(autocorrelation: NDArray) -> NDArray:
    """
    Compute the detector blur kernel from the auto-correlation of the noise.

    It is the equivalent of the steps 4 and 5 of Algorithm 1 in [1]_. For a shift-invariant blur, the square root of the
    covariance matrix becomes the pixel-wise square root of the noise power spectrum.

    Parameters
    ----------
    autocorrelation : NDArray
        The auto-correlation of the noise, from `compute_noise_autocorrelation`. The zero lag should be at the center.

    Returns
    -------
    NDArray
        The blur kernel, which is centered, symmetric, and with sum equal to 1.
        Its half-width is half of the largest lag in the auto-correlation (e.g., 7 x 7 pixels for a largest lag of 6).

    Notes
    -----
    The auto-correlation has no information on the phase of the transfer function. The result is the symmetric kernel, whose
    Fourier transform is not negative. Asymmetric blurs cannot be recovered.

    The electronic noise makes the estimated kernel narrower than the real one, especially at low counts.

    References
    ----------
    .. [1] A. Graas and F. Lucka, "Scintillator decorrelation for self-supervised x-ray radiograph denoising",
       Meas. Sci. Technol. 36 (2025) 065415. https://doi.org/10.1088/1361-6501/addc06
    """
    autocorrelation = _check_centered_window(autocorrelation, "auto-correlation")
    lags = [size // 2 for size in autocorrelation.shape]

    # The square root of the spectrum has a larger support than the auto-correlation
    fft_shape = [spfft.next_fast_len(max(64, 4 * size), real=True) for size in autocorrelation.shape]
    power_spectrum = _rfftn_centered(autocorrelation, fft_shape).real

    max_power = power_spectrum.max()
    if max_power <= 0:
        raise ValueError("The auto-correlation has no positive frequency component")
    clipped_fraction = -power_spectrum.min() / max_power
    if clipped_fraction > MAX_CLIPPED_FRACTION:
        warn(
            f"The noise power spectrum has negative values, down to {-clipped_fraction:.1%} of its maximum, which were"
            " clipped. The kernel may be inaccurate. Consider using more frames, or changing the largest lag.",
            stacklevel=2,
        )

    transfer_func = np.sqrt(np.fmax(power_spectrum, 0))
    kernel = spfft.irfftn(transfer_func, s=fft_shape)[_inds_around_origin([lag // 2 for lag in lags])]
    kernel = (kernel + np.flip(kernel)) / 2
    return kernel / kernel.sum()


def apply_deconvolution(
    imgs: NDArray,
    kernel: NDArray,
    axes: int | Sequence[int] = (-2, -1),
    alpha: float = 0.0,
    pad_width: int | Sequence[int] = 16,
    pad_mode: Literal["edge", "reflect", "symmetric"] = "edge",
    workers: int | None = None,
) -> NDArray:
    """
    Deconvolve the detector blur from an image or a stack of images, to remove the correlations of the noise.

    It implements Eq. 10 in [1]_, with an optional regularization.

    Parameters
    ----------
    imgs : NDArray
        The image or stack of images. They should be dark and flat-field corrected, but not linearized (-log).
        Defective pixels should be corrected beforehand, because the deconvolution spreads them over their neighbors.
    kernel : NDArray
        The blur kernel, with an odd size along each detector axis. It is centered on its middle pixel.
        It can be computed with `compute_blur_kernel`.
    axes : int | Sequence[int], optional
        The detector axes, in the same order as the axes of the kernel. The default is (-2, -1).
        Examples: (-2, -1) for data in the format [w, v, u], and (0, 2) for data in the format [v, w, u].
    alpha : float, optional
        Regularization constant, which limits the amplification of the highest frequencies. The default is 0.0.
        It is relative to the squared transfer function of the blur, whose value is 1 at the zero frequency.
    pad_width : int | Sequence[int], optional
        Minimum padding on each side of the images, in pixels. It can be different for each detector axis. The default is 16.
    pad_mode : Literal["edge", "reflect", "symmetric"], optional
        The padding mode (from `numpy.pad`). The default is "edge".
    workers : int | None, optional
        Number of threads used by the FFTs. The default is None, which means one.

    Returns
    -------
    NDArray
        The deconvolved images, in floating point. Their mean intensity is preserved.

    Raises
    ------
    ValueError
        In case of non-finite pixels, wrong shapes, or a kernel that cannot be inverted without regularization.

    Notes
    -----
    The noise of each pixel increases, because the blur averaged it over the neighboring pixels. This is expected.

    References
    ----------
    .. [1] A. Graas and F. Lucka, "Scintillator decorrelation for self-supervised x-ray radiograph denoising",
       Meas. Sci. Technol. 36 (2025) 065415. https://doi.org/10.1088/1361-6501/addc06
    """
    imgs, axes = _to_images_last(np.asarray(imgs), axes)
    num_axes = len(axes)
    img_shape = imgs.shape[-num_axes:]
    img_axes = tuple(range(-num_axes, 0))

    kernel = _check_centered_window(kernel, "kernel")
    if kernel.ndim != num_axes:
        raise ValueError(f"The kernel is {kernel.ndim}D, but {num_axes} detector axes were given")
    if np.abs(kernel.sum()) <= np.finfo(np.float32).eps * np.abs(kernel).sum():
        raise ValueError("The sum of the kernel should not be zero")
    if alpha < 0:
        raise ValueError(f"`alpha` should not be negative. Given: {alpha}")
    if not np.all(np.isfinite(imgs)):
        raise ValueError("The images contain non-finite pixels, which should be corrected before the deconvolution")

    pads = _expand_per_axis(pad_width, num_axes, "pad_width")
    fft_shape = [
        spfft.next_fast_len(max(size + 2 * pad, size_k), real=True) for size, pad, size_k in zip(img_shape, pads, kernel.shape)
    ]

    transfer_func = _rfftn_centered(kernel / kernel.sum(), fft_shape)
    denominator = transfer_func.real**2 + transfer_func.imag**2 + alpha
    if np.sqrt(denominator.min()) < 1e-12:
        raise ValueError("The kernel suppresses some frequencies completely. Please use `alpha` > 0")
    inv_filter = transfer_func.conj() / denominator
    inv_filter /= inv_filter.flat[0].real

    max_gain = np.abs(inv_filter).max()
    if max_gain > MAX_DECONVOLUTION_GAIN:
        warn(
            f"The deconvolution amplifies the highest frequencies by up to {max_gain:.3g} times. Consider increasing `alpha`.",
            stacklevel=2,
        )

    dtype = np.result_type(imgs.dtype, np.float32)
    # The extra pixels for reaching an efficient FFT size are also padded, to avoid discontinuities next to the images
    paddings = [(pad, size_f - size - pad) for pad, size_f, size in zip(pads, fft_shape, img_shape)]
    imgs = np.pad(imgs.astype(dtype), [(0, 0)] * (imgs.ndim - num_axes) + paddings, mode=pad_mode)

    imgs_f = spfft.rfftn(imgs, axes=img_axes, workers=workers)
    imgs_f *= inv_filter.astype(imgs_f.dtype)
    imgs = spfft.irfftn(imgs_f, s=fft_shape, axes=img_axes, workers=workers)

    crop = tuple(slice(pad, pad + size) for pad, size in zip(pads, img_shape))
    return np.ascontiguousarray(np.moveaxis(imgs[(..., *crop)], img_axes, axes))
