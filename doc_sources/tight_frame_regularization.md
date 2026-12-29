# Learned filters (tight Parseval frame) regularization

The [`Regularizer_TPF`](#regularizers.Regularizer_TPF) family of regularizers
promotes sparsity in the domain of a custom set of convolution filters (filterbank).
These filters can be learned from data, which results in convex regularizers
that are adapted to the type of images to reconstruct. The approach is described
in [1].

## Mathematical description

Given a set of $M$ filters $q_i$, with $N$ pixels each (e.g., $N = 9$ for
$3 \times 3$ filters), the reconstruction problem is:

$$
\hat{x} = \underset{x}{\operatorname{argmin}} \frac{1}{2} \lVert A x - b \rVert_2^2 + R(x)
$$

where the regularization term $R(x)$ depends on the chosen regularizer:

| Regularizer | $R(x)$ |
| --- | --- |
| [`Regularizer_l1TPF`](#regularizers.Regularizer_l1TPF) | $\sum_j \sum_i w_i \lvert (q_i * x)_j \rvert$ |
| [`Regularizer_l21TPF`](#regularizers.Regularizer_l21TPF) | $\sum_j \sqrt{\sum_i (w_i (q_i * x)_j)^2}$ |
| [`Regularizer_HubTPF`](#regularizers.Regularizer_HubTPF) | The l1-norm, but smooth around 0 |

The index $j$ runs over the pixels of the image, and $w_i$ are the weights of the
filters. They all derive from the base class
[`Regularizer_TPF`](#regularizers.Regularizer_TPF), which accepts other l1-based
norms, through its parameter `norm`.

The filters are required to be **orthonormal**. When there are as many filters as
pixels in each filter ($M = N$), we call the frame **complete**. For complete
frames, the operator $W$ that applies all the filters satisfies $W^T W = N I$.
This means that they form a tight frame, and that images can be recovered from
their filter responses.

## Basic usage

The filters should be passed as an array of shape `[num_filters, *filter_shape]`.
In this example, we use the filters of the discrete cosine transform (DCT), which
form a complete frame:

```python
import numpy as np
from scipy.fft import dct

import corrct as cct

filter_size = 3
dct_1d = dct(np.eye(filter_size), axis=0, norm="ortho")
filters = np.einsum("ij,kl->ikjl", dct_1d, dct_1d).reshape((-1, filter_size, filter_size))
```

The regularizer is then used like any other one:

```python
reg_tpf = cct.regularizers.Regularizer_l1TPF(1e-2, filters)

solver_pdhg = cct.solvers.PDHG(regularizer=reg_tpf)

with cct.projectors.ProjectorUncorrected(vol_shape_xy, angles_rad) as p:
    vol, _ = solver_pdhg(p, sino, iterations=100)
```

The regularization weight can be selected with the methods described in the
[parameter tuning](param_tuning.md) tutorial.

## Using learned filters

The filters can be learned with
[auto-denoise](https://github.com/CEA-MetroCarac/auto-denoise). The kernels of
its filterbanks have an additional axis for the input channels, which should be
removed. Given a trained (single channel) `filterbank`, we have:

```python
filters = filterbank.get_kernels().detach().cpu().numpy()[:, 0]
```

## Choice of the norm

The l1-norm is the recommended choice. It treats each filter response
independently, so the regularization adapts to the shape of the filters.

The l21-norm groups all the filter responses of each pixel together. It only
makes sense with **different weights for each filter**. In fact, when a complete
frame has the same weight for all its (non-constant) filters, the sum of the
squared responses is simply the energy of the image patch, minus its average.
This is the same for any set of orthonormal filters, so learning them has no
effect.

## Weights, and the constant filter

The `weight` parameter accepts either one value for all the filters, or one value
per filter.

Complete frames contain a constant filter, whose response is the local average of
the image (i.e., the approximation coefficients, in the wavelets terminology).
Regularizing it reduces the average value of the reconstruction. Moreover, its
response is usually much larger than the others, so it dominates the l21-norm,
and it prevents the other responses from being regularized.
For these reasons, its weight is set to 0 by default. It can be regularized by
passing `min_approx=True`:

| `weight` | `min_approx=False` (default) | `min_approx=True` |
| --- | --- | --- |
| One value | All filters, except constant | All filters |
| One per filter | Constant ignored (with warning, if not 0) | All filters |

The constant filter is identified from its coefficients, so it can be in any
position.

:::{note}
This is the opposite of the default behavior of the wavelet regularizers, where
`min_approx` is `True`.
:::

## Choice of the solver

| Solver | Required filters | Solution |
| --- | --- | --- |
| [`PDHG`](#solvers.PDHG) | Any orthonormal set | Exact |
| [`FISTA`](#solvers.FISTA) | Complete set, including the constant filter | Approximated |

The Huber norm is only supported by PDHG.

FISTA applies the regularization directly to the image, through the proximal
operator of $R(x)$. This operation needs to go back from the filter responses to
the image, so it requires a complete frame. An error is raised, otherwise.

As the filter responses are redundant, there is no closed form for this proximal
operator. We use the average of the proximal operators of the $N$ orthonormal
transforms, which are obtained by dividing the image in non-overlapping patches,
and by shifting the grid of the patches. The solutions of FISTA and PDHG will
then be similar, but not identical. The difference is usually larger for
the l1-norm. When in doubt, use PDHG.

:::{warning}
The weights of FISTA and PDHG are not interchangeable, for any regularizer. FISTA
scales the data fidelity term by the inverse of the projection lengths, so the same
weight results in a much stronger regularization than with PDHG. The weight should be
selected separately for each solver.
:::

## Borders

The parameter `pad_on_demand` selects how to extend the image outside of its
borders. The default is `"edge"`, which replicates the values at the borders.

The properties of the operator $W$ change with the padding mode:

| Mode | $W^T W = N I$ | $W^T$ is the exact adjoint |
| --- | --- | --- |
| `"wrap"` | Everywhere | Everywhere |
| `"constant"` | Except at the borders | Everywhere |
| `"edge"`, `"reflect"`, `"symmetric"` | Except at the borders | Except at the borders |

Here, the borders are the pixels within one filter size from the edges of the
image. Despite this, `"edge"` is the recommended choice: `"wrap"` creates
correlations between opposite sides of the image, while `"constant"` assumes that
the image is 0 outside of the field-of-view, which creates artificial edges when
that is not the case.

## Volumes

The filters are applied to the last axes, by default. This means that 2D filters
can be used on 3D volumes, and they will regularize each slice independently.
Different axes can be selected with the parameter `axes`. For instance, this
applies the filters to the planes formed by the first and last axes:

```python
reg_tpf = cct.regularizers.Regularizer_l1TPF(1e-2, filters, axes=(0, 2))
```

3D filters are also supported.

:::{note}
The filter responses take as much memory as $M$ copies of the volume. This can
quickly become the limiting factor for large volumes, and large filters.
:::

## Computation backends

The convolutions are computed with [PyTorch](https://pytorch.org), if it is
installed, and on the GPU, if available. Otherwise, they are computed with SciPy.
PyTorch is an optional dependency, and it needs to be installed separately.

## Using the operator directly

The operator $W$ is available as
[`TransformConvolutionTightFrame`](#operators.TransformConvolutionTightFrame):

```python
W = cct.operators.TransformConvolutionTightFrame(img.shape, filters, pad_mode="wrap")

coeffs = W(img)  # Shape: [num_filters, *img.shape]

if W.is_complete:
    img_rec = W.T(coeffs) / W.frame_bound  # The same as img
```

## References

[1] M. Unser and S. Ducotterd, "Universal Architectures for the Learning of
Polyhedral Norms and Convex Regularizers," SIAM J. Imaging Sci., vol. 19, no. 2,
pp. 1272–1299, Jun. 2026, doi:
[10.1137/25M176297X](https://doi.org/10.1137/25M176297X).
