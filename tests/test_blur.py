#!/usr/bin/env python

"""Tests for `corrct.processing.blur` module."""

from collections.abc import Sequence

import numpy as np
import pytest
import scipy.ndimage as spimg
import scipy.signal as spsig
from numpy.typing import NDArray

from corrct import processing

COUNTS = 200.0
IMG_SHAPE = (256, 256)


def _gaussian_1d(sigma: float = 0.5, half_width: int = 3) -> NDArray:
    x = np.arange(-half_width, half_width + 1)
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def _gaussian_2d(sigma: float = 0.5, half_width: int = 3) -> NDArray:
    return np.outer(_gaussian_1d(sigma, half_width), _gaussian_1d(sigma, half_width))


def _blur_and_crop(imgs: NDArray, num_axes: int, sigma: float = 0.5, half_width: int = 3) -> NDArray:
    """Blur the images and discard the borders, so that the result is neither periodic nor affected by the borders."""
    for ax in range(-num_axes, 0):
        imgs = spimg.convolve1d(imgs, _gaussian_1d(sigma, half_width), axis=ax)
    return imgs[(..., *[slice(half_width, -half_width)] * num_axes)]


def _create_frames(
    seed: int,
    num_frames: int,
    img_shape: Sequence[int] = IMG_SHAPE,
    counts: float = COUNTS,
    flux: NDArray | None = None,
    sigma: float = 0.5,
) -> NDArray:
    """Simulate repeated frames of a uniform beam."""
    rng = np.random.default_rng(seed)
    if flux is None:
        flux = np.ones(num_frames)
    expected = counts * flux.reshape([-1, *[1] * len(img_shape)])
    photons = rng.poisson(expected, size=[num_frames, *[size + 6 for size in img_shape]])
    return _blur_and_crop(photons.astype(np.float64), num_axes=len(img_shape), sigma=sigma)


def _estimate_kernel(frames: NDArray, **kwds) -> NDArray:
    return processing.compute_blur_kernel(processing.compute_noise_autocorrelation(frames, **kwds))


def _error(kernel: NDArray, expected: NDArray) -> float:
    return float(np.linalg.norm(kernel - expected) / np.linalg.norm(expected))


@pytest.fixture(scope="module")
def frames() -> NDArray:
    """Create the default frames."""
    return _create_frames(seed=0, num_frames=60)


class TestNoiseAutocorrelation:
    """Tests for the computation of the noise auto-correlation."""

    def test_000_direct_computation(self):
        """Compare against the definition, computed with explicit loops over the lags, on masked and uneven images."""
        rng = np.random.default_rng(0)
        frames = 100 + rng.normal(size=(5, 13, 18))
        mask = rng.random(frames.shape[1:]) > 0.1
        lags = (2, 3)

        noise = np.diff(frames, axis=0)
        noise *= mask / np.sqrt(np.mean(noise**2, axis=0))
        expected = np.empty([2 * lag + 1 for lag in lags])
        for lag_v in range(-lags[0], lags[0] + 1):
            for lag_u in range(-lags[1], lags[1] + 1):
                pairs = [
                    (slice(max(0, -lag), min(size, size - lag)), slice(max(0, lag), min(size, size + lag)))
                    for lag, size in zip((lag_v, lag_u), mask.shape)
                ]
                inds_1, inds_2 = zip(*pairs)
                num_pairs = np.sum(mask[inds_1] & mask[inds_2]) * len(noise)
                total = np.sum(noise[(slice(None), *inds_1)] * noise[(slice(None), *inds_2)])
                expected[lag_v + lags[0], lag_u + lags[1]] = total / num_pairs

        autocorr = processing.compute_noise_autocorrelation(frames, max_lag=lags, mask=mask, normalize_flux=False)
        assert np.allclose(autocorr, expected, atol=1e-10)

    def test_001_float32(self, frames: NDArray):
        """Single precision should be sufficient."""
        autocorr_64 = processing.compute_noise_autocorrelation(frames[:10])
        autocorr_32 = processing.compute_noise_autocorrelation(frames[:10].astype(np.float32))
        assert np.allclose(autocorr_64, autocorr_32, atol=1e-6)

    def test_002_axes(self, frames: NDArray):
        """The position of the frame axis should not matter, and transposing the detector transposes the result."""
        frames = frames[:5, :64, :80]
        expected = processing.compute_noise_autocorrelation(frames, max_lag=(4, 6))
        assert expected.shape == (9, 13)

        frames_vwu = np.moveaxis(frames, 0, 1)
        assert np.allclose(processing.compute_noise_autocorrelation(frames_vwu, max_lag=(4, 6), axes=(0, 2)), expected)
        assert np.allclose(processing.compute_noise_autocorrelation(frames_vwu, max_lag=(6, 4), axes=(2, 0)), expected.T)

    def test_003_errors(self):
        """Wrong inputs should raise clear errors."""
        frames = np.random.default_rng(0).normal(100, 1, size=(5, 20, 20))
        with pytest.raises(ValueError, match="frames are needed"):
            processing.compute_noise_autocorrelation(frames[:2])
        with pytest.raises(ValueError, match="frames are needed"):
            processing.compute_noise_autocorrelation(frames, stride=4)
        with pytest.raises(ValueError, match="should be smaller than the image"):
            processing.compute_noise_autocorrelation(frames, max_lag=10)
        with pytest.raises(ValueError, match="one axis for the frames"):
            processing.compute_noise_autocorrelation(frames, axes=-1)
        with pytest.raises(ValueError, match="shape of the mask"):
            processing.compute_noise_autocorrelation(frames, max_lag=2, mask=np.ones((20, 19)))
        with pytest.raises(ValueError, match="Not enough valid pixels"):
            processing.compute_noise_autocorrelation(np.ones_like(frames), max_lag=2)
        with pytest.raises(ValueError, match="should be positive"):
            processing.compute_noise_autocorrelation(frames - 200, max_lag=2)
        with pytest.raises(ValueError, match="Unknown method"):
            processing.compute_noise_autocorrelation(frames, method="median")  # type: ignore


class TestBlurKernel:
    """Tests for the estimation of the blur kernel."""

    @pytest.mark.parametrize("half_width", [1, 2, 3, 5])
    def test_000_exact(self, half_width: int):
        """The kernel should be recovered from its exact auto-correlation."""
        expected = _gaussian_2d(half_width=half_width)
        autocorr = spsig.convolve(expected, expected, mode="full")
        kernel = processing.compute_blur_kernel(autocorr / autocorr.max())

        assert kernel.shape == (2 * half_width + 1,) * 2
        assert _error(kernel, expected) < 1e-6

    @pytest.mark.parametrize("max_lag", [2, 5, 6, 8])
    def test_001_properties(self, frames: NDArray, max_lag: int):
        """The kernel should have odd size, be centered and symmetric, and have a sum of 1."""
        kernel = _estimate_kernel(frames[:10], max_lag=max_lag)
        assert kernel.shape == (2 * (max_lag // 2) + 1,) * 2
        assert np.isclose(kernel.sum(), 1)
        assert np.allclose(kernel, np.flip(kernel))
        assert np.argmax(kernel) == kernel.size // 2

    @pytest.mark.parametrize("num_frames, limit", [(30, 0.03), (60, 0.015)])
    def test_002_accuracy(self, frames: NDArray, num_frames: int, limit: float):
        """The error should decrease with the number of frames."""
        assert _error(_estimate_kernel(frames[:num_frames]), _gaussian_2d()) < limit

    def test_003_drift(self):
        """Slow drifts should not affect the difference method, even without flux normalization."""
        frames = _create_frames(seed=1, num_frames=60, flux=np.linspace(1, 0.9, 60))
        assert _error(_estimate_kernel(frames, normalize_flux=False), _gaussian_2d()) < 0.02
        assert _error(_estimate_kernel(frames), _gaussian_2d()) < 0.02
        assert _error(_estimate_kernel(frames, method="mean"), _gaussian_2d()) < 0.02

    @pytest.mark.parametrize("counts", [200.0, 10000.0])
    def test_004_flux_jitter(self, counts: float):
        """Random changes of the flux should be corrected by the flux normalization."""
        flux = 1 + 0.01 * np.random.default_rng(2).normal(size=60)
        frames = _create_frames(seed=2, num_frames=60, counts=counts, flux=flux)
        assert _error(_estimate_kernel(frames), _gaussian_2d()) < 0.02

        autocorr = processing.compute_noise_autocorrelation(frames, normalize_flux=False)
        assert autocorr[0, 0] > 0.03

    def test_005_invalid_pixels(self, frames: NDArray):
        """Constant, non-finite, and masked pixels should be excluded."""
        rng = np.random.default_rng(3)
        labels = rng.choice(4, size=IMG_SHAPE, p=[0.985, 0.005, 0.005, 0.005])
        frames = frames.copy()
        frames[:, labels == 1] = 1000
        frames[7, labels == 2] = np.nan
        frames[:, labels == 3] *= rng.random((60, np.sum(labels == 3)))

        kernel = _estimate_kernel(frames, mask=labels != 3)
        assert _error(kernel, _gaussian_2d()) < 0.02

    def test_006_unsigned_integers(self, frames: NDArray):
        """Raw data in unsigned integers should not overflow."""
        assert _error(_estimate_kernel(np.round(frames).astype(np.uint16)), _gaussian_2d()) < 0.02

    @pytest.mark.parametrize("normalize_flux", [True, False])
    def test_007_detector_1d(self, normalize_flux: bool):
        """Line detectors should be supported."""
        frames = _create_frames(seed=4, num_frames=3000, img_shape=(512,))
        assert _error(_estimate_kernel(frames, axes=-1, normalize_flux=normalize_flux), _gaussian_1d()) < 0.01

    def test_008_clipping(self):
        """Invalid auto-correlations should produce a warning, or an error when even-sized."""
        with pytest.warns(UserWarning, match="negative values"):
            processing.compute_blur_kernel(np.array([0.9, 1.0, 0.9]))
        with pytest.raises(ValueError, match="odd size"):
            processing.compute_blur_kernel(np.ones((4, 5)))


class TestDeconvolution:
    """Tests for the deconvolution."""

    def test_000_decorrelation(self, frames: NDArray):
        """The noise should become uncorrelated, with the standard deviation of Poisson noise and the same mean."""
        autocorr = processing.compute_noise_autocorrelation(frames)
        imgs = processing.apply_deconvolution(frames, processing.compute_blur_kernel(autocorr))
        autocorr_dec = processing.compute_noise_autocorrelation(imgs)

        off_center = np.arange(autocorr.size) != autocorr.size // 2
        assert np.abs(autocorr.flatten()[off_center]).max() > 0.2
        assert np.abs(autocorr_dec.flatten()[off_center]).max() < 0.01

        assert np.isclose(imgs.mean() / frames.mean(), 1, atol=1e-4)
        assert 13 < imgs.std(axis=0).mean() < 14.5

    def test_001_borders(self):
        """The padding should avoid artifacts at the borders."""
        shape = [size + 6 for size in IMG_SHAPE]
        ramp = np.broadcast_to(np.linspace(40, 200, shape[1]), shape)
        blurred = _blur_and_crop(ramp, num_axes=2)
        expected = ramp[3:-3, 3:-3]

        img = processing.apply_deconvolution(blurred, _gaussian_2d())
        assert np.abs(img - expected).max() < 0.5
        img_no_pad = processing.apply_deconvolution(blurred, _gaussian_2d(), pad_width=0)
        assert np.abs(img_no_pad - expected).max() > 0.5

    @pytest.mark.parametrize("alpha", [0.0, 0.1])
    def test_002_stacks_and_axes(self, frames: NDArray, alpha: float):
        """Stacks with any order of the axes should give the same result as the single images."""
        frames = frames[:6, :50, :63]
        kernel = np.outer(_gaussian_1d(0.4, half_width=2), _gaussian_1d(0.6))
        expected = np.stack([processing.apply_deconvolution(img, kernel, alpha=alpha) for img in frames])

        assert np.allclose(processing.apply_deconvolution(frames, kernel, alpha=alpha), expected)
        imgs = processing.apply_deconvolution(frames.reshape([2, 3, 50, 63]), kernel, alpha=alpha)
        assert np.allclose(imgs.reshape(frames.shape), expected)
        imgs = processing.apply_deconvolution(np.moveaxis(frames, 0, 1), kernel, axes=(0, 2), alpha=alpha)
        assert np.allclose(np.moveaxis(imgs, 1, 0), expected)

    @pytest.mark.parametrize("alpha", [0.0, 0.01, 1.0])
    def test_003_mean_intensity(self, alpha: float):
        """The regularization should not change the intensity."""
        img = processing.apply_deconvolution(np.full((40, 50), 3.0), _gaussian_2d(), alpha=alpha)
        assert np.allclose(img, 3)

    def test_004_ill_conditioned(self):
        """Large blurs should produce a warning, and singular ones an error, unless they are regularized."""
        img = np.random.default_rng(5).normal(100, 1, size=(40, 50))
        with pytest.warns(UserWarning, match="Consider increasing `alpha`"):
            processing.apply_deconvolution(img, _gaussian_2d(sigma=1.0))
        kernel = np.array([0.25, 0.5, 0.25])
        with pytest.raises(ValueError, match="use `alpha` > 0"):
            processing.apply_deconvolution(img, kernel, axes=-1)
        assert np.all(np.isfinite(processing.apply_deconvolution(img, kernel, axes=-1, alpha=1e-2)))

    def test_005_errors(self):
        """Wrong inputs should raise clear errors."""
        img = np.ones((40, 50))
        with pytest.raises(ValueError, match="kernel is 1D"):
            processing.apply_deconvolution(img, _gaussian_1d())
        with pytest.raises(ValueError, match="odd size"):
            processing.apply_deconvolution(img, np.ones((2, 3)))
        with pytest.raises(ValueError, match="should not be negative"):
            processing.apply_deconvolution(img, _gaussian_2d(), alpha=-1)
        with pytest.raises(ValueError, match="`pad_width` should be"):
            processing.apply_deconvolution(img, _gaussian_2d(), pad_width=-1)
        img[3, 4] = np.nan
        with pytest.raises(ValueError, match="non-finite pixels"):
            processing.apply_deconvolution(img, _gaussian_2d())


@pytest.mark.parametrize("dtype, expected", [(np.uint16, np.float32), (np.float32, np.float32), (np.float64, np.float64)])
def test_inputs_and_dtypes(frames: NDArray, dtype: type, expected: type):
    """The inputs should not be modified, and the floating point precision should be preserved."""
    frames = frames[:5].astype(dtype)
    mask = np.ones(IMG_SHAPE, dtype=bool)
    frames_copy, mask_copy = frames.copy(), mask.copy()
    for array in (frames, mask):
        array.setflags(write=False)

    autocorr = processing.compute_noise_autocorrelation(frames, mask=mask)
    autocorr_copy = autocorr.copy()
    kernel = processing.compute_blur_kernel(autocorr)
    kernel_copy = kernel.copy()
    imgs = processing.apply_deconvolution(frames, kernel)

    assert imgs.dtype == expected
    assert np.array_equal(frames, frames_copy)
    assert np.array_equal(mask, mask_copy)
    assert np.array_equal(autocorr, autocorr_copy)
    assert np.array_equal(kernel, kernel_copy)
