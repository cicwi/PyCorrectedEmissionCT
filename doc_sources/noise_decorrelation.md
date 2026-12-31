# Noise decorrelation

In indirect X-ray detectors, the light spreads in the scintillator before reaching the
sensor. This blur happens after the photon noise has been generated, so it correlates the
noise of neighboring pixels.
Uncorrelated noise is an assumption of many methods, including self-supervised denoising
and the weighted least-squares data terms with diagonal weights.

The module [](#processing.blur) estimates the blur from the noise of repeated static frames,
and removes it with a deconvolution. It implements the method described in:

* A. Graas and F. Lucka, "Scintillator decorrelation for self-supervised x-ray radiograph
denoising," Meas. Sci. Technol., vol. 36, 065415, 2025.
[https://doi.org/10.1088/1361-6501/addc06](https://doi.org/10.1088/1361-6501/addc06)

## Usage

The method has three separate steps, so that the kernel can be inspected and reused:
```Python
import numpy as np
import corrct as cct

# Stacks of images, with axes: [w, v, u]
flats = flats_raw.astype(np.float32) - dark
projs = projs_raw.astype(np.float32) - dark

# 1. Auto-correlation of the noise, from the flats
autocorr = cct.processing.blur.compute_noise_autocorrelation(flats, max_lag=6)

# 2. Blur kernel, with 7 x 7 pixels
kernel = cct.processing.blur.compute_blur_kernel(autocorr)

# 3. Deconvolution of the flat-field corrected projections
trans = projs / flats.mean(axis=0)
trans = cct.processing.blur.apply_deconvolution(trans, kernel)

data = cct.processing.pre.apply_minus_log(trans)
```

The argument `axes` selects the detector axes. For projections with axes `[v, w, u]`, it
should be `axes=(0, 2)`. For 1D detectors, it should be `axes=-1`.

## Estimating the kernel

* **Frames**: flats are preferred, because the method assumes that the signal is locally
smooth. Repeated projections of a static sample can also be used. A few tens of frames are
recommended.
* **Flux changes**: a change of the incoming flux between frames correlates all the pixels.
For this reason, the frames are scaled to the same mean by default (`normalize_flux`). This
requires subtracting the dark. It does not correct for changes of the beam shape.
* **Drifts**: the default method "difference" subtracts consecutive frames, which also
suppresses slow changes of the beam shape. If the detector has lag, `stride` should be
increased.
* **Invalid pixels**: constant and non-finite pixels are ignored. Other pixels, like the
saturated ones, can be excluded with `mask`.
* **Largest lag**: it should be twice the half-width of the kernel. It can be increased until
the kernel stops changing.

## Order of the processing steps

The recommended order is: dark subtraction, flat-field, deconvolution, and then `-log`.

* The deconvolution is linear, so it should come before `-log`.
* The gain variations between pixels arise after the blur. If they are not corrected, the
deconvolution amplifies them.
* The deconvolution spreads defective pixels over their neighbors. They should be corrected
beforehand.

## What to expect

* **The noise of each pixel increases.** The blur averages the noise over neighboring pixels,
and the deconvolution reverts this. For instance, with 200 photons per pixel and a Gaussian
blur with a standard deviation of 0.5 pixels, the standard deviation of the noise goes from
9.0 to 13.8. The value for Poisson noise is 14.1.
* **Only symmetric blurs can be recovered.** The auto-correlation has no information about the
phase of the transfer function.
* **Electronic noise makes the kernel narrower**, especially at low counts. A kernel from the
flats can then over-correct strongly absorbing regions, where neighboring pixels become
negatively correlated.
* **Large blurs require regularization.** For Gaussian blurs with standard deviations of 0.5,
0.7 and 1.0 pixels, the highest frequencies are amplified by about 3, 30, and 5000 times. The
argument `alpha` limits this amplification, but it leaves some correlation.
