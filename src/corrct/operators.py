#!/usr/bin/env python3
"""
Operators module.

@author: Nicola VIGANÒ, Computational Imaging group, CWI, The Netherlands,
and ESRF - The European Synchrotron, Grenoble, France
"""

import copy as cp
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
import scipy.signal as spsig
from numpy.typing import ArrayLike, NDArray
from scipy.sparse.linalg import LinearOperator

try:
    import pywt

    has_pywt = True
    use_swtn = pywt.version.version >= "1.0.2"  # type: ignore
    if not use_swtn:
        print("WARNING - pywavelets version is too old (<1.0.2)")
except ImportError:
    has_pywt = False
    use_swtn = False
    print("WARNING - pywt was not found")


try:
    import torch as pt

    __has_torch__ = True
except ImportError:
    __has_torch__ = False


NDArrayInt = NDArray[np.integer]


class BaseTransform(LinearOperator, ABC):
    """Base operator class.

    It implements the linear operator behavior that can be used with the solvers in the `.solvers` module,
    and by the solvers in `scipy.sparse.linalg`.

    Parameters
    ----------
    dir_shape : NDArrayInt
        Shape of the direct space.
    adj_shape : NDArrayInt
        Shape of the adjoint space

    Attributes
    ----------
    is_dir_operator : bool
        Flag indicating if the operator is a direct operator.

    Notes
    -----
        It assumes that the fields `dir_shape` and `adj_shape` have been set during the initialization of the derived classes.
    """

    dir_shape: NDArrayInt
    adj_shape: NDArrayInt

    def __init__(self) -> None:
        """Initialize the base operator class."""
        num_cols = np.prod(self.dir_shape)
        num_rows = np.prod(self.adj_shape)
        super().__init__(np.float32, [num_rows, num_cols])
        self.is_dir_operator = True

    def _matvec(self, x: NDArray) -> NDArray:
        """Implement the direct operator for column vectors from the right.

        Parameters
        ----------
        x : NDArray
            Either row from the left or column from the right.

        Returns
        -------
        NDArray
            Result of applying the direct operator.
        """
        if self.is_dir_operator:
            x = x.reshape(self.dir_shape)
            return self._op_direct(x).flatten()
        else:
            x = x.reshape(self.adj_shape)
            return self._op_adjoint(x).flatten()

    def rmatvec(self, x: NDArray) -> NDArray:
        """Implement the direct operator for row vectors from the left.

        Parameters
        ----------
        x : NDArray
            Either row from the left or column from the right on transpose.

        Returns
        -------
        NDArray
            Result of applying the direct operator for row vectors.
        """
        if self.is_dir_operator:
            x = x.reshape(self.adj_shape)
            return self._op_adjoint(x).flatten()
        else:
            x = x.reshape(self.dir_shape)
            return self._op_direct(x).flatten()

    def _transpose(self) -> "BaseTransform":
        """Create the transpose operator.

        Returns
        -------
        BaseTransform
            The transpose operator.
        """
        Op_t = cp.copy(self)
        Op_t.shape = [Op_t.shape[1], Op_t.shape[0]]
        Op_t.is_dir_operator = False
        return Op_t

    def _adjoint(self) -> "BaseTransform":
        """Create the adjoint operator.

        Returns
        -------
        BaseTransform
            The adjoint operator.
        """
        return self._transpose()

    def absolute(self) -> "BaseTransform":
        """Return the absolute value of the operator.

        Returns
        -------
        BaseTransform
            The absolute value operator.
        """
        return self

    def explicit(self) -> NDArray:
        """Return the explicit transformation matrix associated with the operator.

        Returns
        -------
        NDArray
            The explicit transformation matrix, as a NumPy array.
        """
        He = np.empty(self.shape, dtype=self.dtype)
        if self.is_dir_operator:
            dim_size = np.prod(self.dir_shape)
        else:
            dim_size = np.prod(self.adj_shape)
        for ii in range(dim_size):
            xii = np.zeros((dim_size,))
            xii[ii] = 1
            He[:, ii] = self * xii
        return He

    def __call__(self, x: NDArray) -> NDArray:
        """Apply the operator to the input vector `x`.

        Parameters
        ----------
        x : NDArray
            Input vector.

        Returns
        -------
        result : NDArray
            The result of applying the operator to `x`.
        """
        if self.is_dir_operator:
            return self._op_direct(x)
        else:
            return self._op_adjoint(x)

    @abstractmethod
    def _op_direct(self, x: NDArray) -> NDArray:
        """Apply the operator to the data.

        Parameters
        ----------
        x : NDArray
            Data to process.

        Returns
        -------
        NDArray
            The processed data.
        """

    @abstractmethod
    def _op_adjoint(self, x: NDArray) -> NDArray:
        """Apply the adjoint operator to the data.

        Parameters
        ----------
        x : NDArray
            Data to process.

        Returns
        -------
        NDArray
            The processed data.
        """


class TransformFunctions(BaseTransform):
    """Transform class that uses callables."""

    def __init__(
        self,
        dir_shape: ArrayLike | NDArray,
        adj_shape: ArrayLike | NDArray,
        A: Callable[[NDArray], NDArray],
        At: Callable[[NDArray], NDArray] | None = None,
    ) -> None:
        """Initialize the callable transform.

        If the adjoint of the function is not given, the function is considered symmetric.

        Parameters
        ----------
        dir_shape : ArrayLike
            Shape of the direct space.
        adj_shape : ArrayLike
            Shape of the adjoint space.
        A : Callable[[NDArray], NDArray]
            The transform function.
        At : Callable[[NDArray], NDArray] | None, optional
            The adjoint transform function, by default None
        """
        self.dir_shape = np.array(dir_shape, ndmin=1, dtype=int)
        self.adj_shape = np.array(adj_shape, ndmin=1, dtype=int)
        self.A = A
        self.At = At
        super().__init__()

    def _op_direct(self, x: NDArray) -> NDArray:
        """Apply the operator to the data.

        Parameters
        ----------
        x : NDArray
            Data to process.

        Returns
        -------
        NDArray
            The processed data.
        """
        return self.A(x)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        """Apply the adjoint operator to the data.

        Parameters
        ----------
        x : NDArray
            Data to process.

        Returns
        -------
        NDArray
            The processed data.
        """
        if self.At is not None:
            return self.At(x)
        else:
            return self.A(x)

    def absolute(self) -> "TransformFunctions":
        """Compute the absolute value of the operator. Raise an error, because not supported.

        Raises
        ------
        AttributeError
            Not supported operation.
        """
        raise AttributeError("Callable transform class does not support computing its absolute value.")


class ProjectorOperator(BaseTransform):
    """Base projector class that fixes the projection interface."""

    @property
    def vol_shape(self) -> NDArrayInt:
        """Expose the direct space shape as volume shape.

        Returns
        -------
        NDArray
            The volume shape.
        """
        return self.dir_shape

    @property
    def prj_shape(self) -> NDArrayInt:
        """Expose the adjoint space shape as projection shape.

        Returns
        -------
        NDArray
            The projection shape.
        """
        return self.adj_shape

    @vol_shape.setter
    def vol_shape(self, new_shape: Sequence[int] | NDArray) -> None:
        self.dir_shape = np.array(new_shape, ndmin=1, dtype=int)

    @prj_shape.setter
    def prj_shape(self, new_shape: Sequence[int] | NDArray) -> None:
        self.adj_shape = np.array(new_shape, ndmin=1, dtype=int)

    @abstractmethod
    def fp(self, x: NDArray) -> NDArray:
        """
        Define the interface of the forward-projection.

        Parameters
        ----------
        x : NDArray
            Input volume.

        Returns
        -------
        NDArray
            The projection data.
        """

    @abstractmethod
    def bp(self, x: NDArray) -> NDArray:
        """
        Define the interface for the back-projection.

        Parameters
        ----------
        x : NDArray
            Input projection data.

        Returns
        -------
        NDArray
            The back-projected volume.
        """

    def _op_direct(self, x: NDArray) -> NDArray:
        return self.fp(x)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return self.bp(x)

    def get_pre_weights(self) -> NDArray | None:
        """Compute the pre-weights of the projector geometry (notably for cone-beam geometries).

        Returns
        -------
        NDArray | None
            The computed detector weights
        """
        return None


class TransformIdentity(BaseTransform):
    """Identity operator."""

    def __init__(self, x_shape: ArrayLike | NDArray):
        """Identity operator.

        Parameters
        ----------
        x_shape : ArrayLike | NDArray
            Shape of the data.
        """
        self.dir_shape = np.array(x_shape, ndmin=1, dtype=int)
        self.adj_shape = np.array(x_shape, ndmin=1, dtype=int)
        super().__init__()

    def _op_direct(self, x: NDArray) -> NDArray:
        # Always return a new array, like all the other operators: the solvers modify the results of the operators in-place
        return x.copy()

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return x.copy()


class TransformDiagonalScaling(BaseTransform):
    """Diagonal scaling operator."""

    scale: NDArray

    def __init__(self, x_shape: Sequence[int] | NDArray, scale: float | Sequence[float] | NDArray):
        """Diagonal scaling operator.

        Parameters
        ----------
        x_shape : Sequence[int]
            Shape of the data.
        scale : float | Sequence[float] | NDArray
            Operator diagonal.
        """
        self.scale = np.array(scale)
        self.dir_shape = np.array(x_shape, ndmin=1, dtype=int)
        self.adj_shape = np.array(x_shape, ndmin=1, dtype=int)
        super().__init__()

    def absolute(self) -> "TransformDiagonalScaling":
        """Return the projection operator using the absolute value of the projection coefficients.

        Returns
        -------
        TransformDiagonalScaling
            The absolute value operator
        """
        return TransformDiagonalScaling(self.dir_shape, np.abs(self.scale))

    def _op_direct(self, x: NDArray) -> NDArray:
        return self.scale * x

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return self.scale * x


class BaseTransformConvolution(BaseTransform):
    """
    Base convolution operator, for sets of convolution kernels (filterbanks).

    The direct operator computes the convolution of the input with each kernel, and it stacks the results along a new first
    axis. The adjoint operator computes the sum of the convolutions with the respective flipped kernels.

    Parameters
    ----------
    x_shape : Sequence[int] | NDArray
        Shape of the direct space.
    kernels : NDArray
        The convolution kernels, with shape: [num_filters, *kernel_shape].
        The kernels should have the same number of dimensions as the direct space.
    pad_mode : Literal["constant", "edge", "reflect", "symmetric", "wrap"], optional
        The padding mode to use for the linear convolution. The default is "edge".
    backend : Literal["torch", "scipy"], optional
        The backend to use for the convolution operations. The default is "torch" if available, otherwise "scipy".

    Notes
    -----
    The padding mode is used for both the direct and the adjoint operators. As a consequence, they are the exact adjoint of
    each other only for the padding modes "constant" and "wrap". For the other modes, they differ close to the borders
    (i.e., within half of the kernel size).
    """

    kernels_dir: NDArray
    kernels_adj: NDArray
    pad_mode: str
    backend: str
    num_filters: int

    def __init__(
        self,
        x_shape: Sequence[int] | NDArray,
        kernels: NDArray,
        pad_mode: Literal["constant", "edge", "reflect", "symmetric", "wrap"] = "edge",
        backend: Literal["torch", "scipy"] = "torch" if __has_torch__ else "scipy",
    ):
        self.pad_mode = pad_mode.lower()
        self.backend = backend.lower()

        if self.backend not in ("torch", "scipy"):
            raise ValueError(f"Unknown backend: '{backend}'. Available backends are: 'torch' | 'scipy'.")
        if self.backend == "torch" and not __has_torch__:
            raise ValueError(f"PyTorch is not available. Please use {self.__class__.__name__} with the backend 'scipy'.")

        num_dims = len(x_shape)
        if np.ndim(kernels) != num_dims + 1:
            raise ValueError(
                f"Expected kernels with shape [num_filters, *kernel_shape], where kernel_shape has {num_dims} dimensions"
                f" (like {x_shape = }), but got an array of shape {np.shape(kernels)}."
            )

        if self.backend == "torch":
            if num_dims == 1:
                self.conv_d = pt.nn.functional.conv1d
                self.conv_t = pt.nn.functional.conv_transpose1d
            elif num_dims == 2:
                self.conv_d = pt.nn.functional.conv2d
                self.conv_t = pt.nn.functional.conv_transpose2d
            elif num_dims == 3:
                self.conv_d = pt.nn.functional.conv3d
                self.conv_t = pt.nn.functional.conv_transpose3d
            else:
                raise ValueError(
                    f"The backend 'torch' does not support {num_dims}-dimensional convolutions ({x_shape = })."
                    " Please use the backend 'scipy'."
                )
            self.device = "cuda" if pt.cuda.is_available() else "cpu"

        self._set_kernels(np.array(kernels, dtype=np.float32))

        self.dir_shape = np.array(x_shape, ndmin=1, dtype=int)
        self.adj_shape = np.array([self.num_filters, *x_shape], ndmin=1, dtype=int)

        super().__init__()

    def _set_kernels(self, kernels: NDArray) -> None:
        self.num_filters = len(kernels)
        self.kernels_dir = kernels
        self.kernels_adj = np.ascontiguousarray(np.flip(kernels, axis=tuple(range(1, kernels.ndim))))

        if self.backend == "torch":
            # PyTorch computes correlations instead of convolutions, so it needs the flipped kernels
            self.k_t = pt.from_numpy(self.kernels_adj[:, None, ...]).to(self.device)

    def absolute(self) -> "BaseTransformConvolution":
        """
        Return the convolution operator using the absolute value of the kernel coefficients.

        Returns
        -------
        BaseTransformConvolution
            The absolute value of the convolution operator. All the other properties of the operator are preserved.
        """
        op_abs = cp.copy(self)
        op_abs._set_kernels(np.abs(self.kernels_dir))
        return op_abs

    def _get_padding(self) -> list[tuple[int, int]]:
        return [(s // 2, (s - 1) // 2) for s in self.kernels_dir.shape[1:]]

    def _op_direct(self, x: NDArray) -> NDArray:
        x = np.pad(x, pad_width=self._get_padding(), mode=self.pad_mode)  # type: ignore

        if self.backend == "torch":
            x_t = pt.from_numpy(x.astype(np.float32))[None, None, ...].to(self.device)
            return self.conv_d(x_t, self.k_t)[0].cpu().numpy()
        else:
            return np.stack([spsig.convolve(x, k, mode="valid") for k in self.kernels_dir], axis=0)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        # The padding of the adjoint is flipped, compared to the direct operation. This matters for even-sized kernels
        pad_width = [(0, 0), *[(pw_post, pw_pre) for pw_pre, pw_post in self._get_padding()]]
        x = np.pad(x, pad_width=pad_width, mode=self.pad_mode)  # type: ignore

        if self.backend == "torch":
            x_t = pt.from_numpy(x.astype(np.float32))[None, ...].to(self.device)
            y = self.conv_t(x_t, self.k_t)[0, 0].cpu().numpy()
            # Transposed convolutions compute the "full" convolution, while we only need the "valid" region
            valid = tuple(slice(s - 1, y_s - (s - 1)) for s, y_s in zip(self.kernels_dir.shape[1:], y.shape))
            return np.ascontiguousarray(y[valid])
        else:
            return np.sum([spsig.convolve(x_f, k, mode="valid") for x_f, k in zip(x, self.kernels_adj)], axis=0)


class TransformConvolution(BaseTransformConvolution):
    """
    Convolution operator, with a single kernel.

    Parameters
    ----------
    x_shape : Sequence[int] | NDArray
        Shape of the direct space.
    kernel : NDArray
        The convolution kernel.
    pad_mode : Literal["constant", "edge", "reflect", "symmetric", "wrap"], optional
        The padding mode to use for the linear convolution. The default is "edge".
    is_symm : bool, optional
        Whether the operator is symmetric or not. If not, the adjoint operator is the identity. The default is True.
    backend : Literal["torch", "scipy"], optional
        The backend to use for the convolution operations. The default is "torch" if available, otherwise "scipy".
    """

    is_symm: bool

    def __init__(
        self,
        x_shape: Sequence[int] | NDArray,
        kernel: NDArray,
        pad_mode: Literal["constant", "edge", "reflect", "symmetric", "wrap"] = "edge",
        is_symm: bool = True,
        backend: Literal["torch", "scipy"] = "torch" if __has_torch__ else "scipy",
    ):
        super().__init__(x_shape, kernels=np.array(kernel, ndmin=len(x_shape))[None, ...], pad_mode=pad_mode, backend=backend)
        # With only one kernel, we do not need the filter axis
        self.adj_shape = self.dir_shape.copy()
        self.is_symm = is_symm

    def _op_direct(self, x: NDArray) -> NDArray:
        return super()._op_direct(x)[0]

    def _op_adjoint(self, x: NDArray) -> NDArray:
        if self.is_symm:
            return super()._op_adjoint(x[None, ...])
        else:
            return x.copy()

    @property
    def kernel(self) -> NDArray:
        """
        Return the convolution kernel.

        Returns
        -------
        NDArray
            A copy of the convolution kernel.
        """
        return self.kernels_dir[0, ...].copy()


class TransformConvolutionTightFrame(BaseTransformConvolution):
    r"""
    Convolution operator, whose kernels form a tight Parseval frame.

    Given a set of :math:`M` orthonormal kernels :math:`q_i` with :math:`N` pixels each, the frame is **complete** when
    :math:`M = N`. In that case, the frame is also tight, and :math:`W^T W = N I`. As a consequence, the inverse of the direct
    operator is the adjoint operator divided by the frame bound :math:`N`.

    Parameters
    ----------
    x_shape : Sequence[int] | NDArray
        Shape of the direct space.
    kernels : NDArray
        The convolution kernels, with shape: [num_filters, *kernel_shape]. They should be orthonormal.
    pad_mode : Literal["constant", "edge", "reflect", "symmetric", "wrap"], optional
        The padding mode to use for the linear convolution. The default is "edge".
    backend : Literal["torch", "scipy"], optional
        The backend to use for the convolution operations. The default is "torch" if available, otherwise "scipy".
    axes : Sequence[int] | NDArray | None, optional
        The axes of the direct space over which to apply the kernels. There should be one for each kernel dimension.
        This allows, for instance, to apply 2D kernels to each slice of a 3D volume.
        If None, it uses the last axes of the direct space. The default is None.

    Raises
    ------
    ValueError
        When the kernels are not orthonormal, or their dimensions do not match the axes.

    Notes
    -----
    The relation :math:`W^T W = N I` holds up to the borders only for ``pad_mode="wrap"``. For all the other padding modes, it
    holds everywhere, except within one kernel size from the borders. The default is still "edge", because it does not
    introduce correlations between opposite borders, and it does not assume that the image goes to 0 outside of the borders.
    """

    def __init__(
        self,
        x_shape: Sequence[int] | NDArray,
        kernels: NDArray,
        pad_mode: Literal["constant", "edge", "reflect", "symmetric", "wrap"] = "edge",
        backend: Literal["torch", "scipy"] = "torch" if __has_torch__ else "scipy",
        axes: Sequence[int] | NDArray | None = None,
    ):
        kernels = np.array(kernels)
        kernels_matrix = kernels.reshape([len(kernels), -1])
        gram_matrix = kernels_matrix @ kernels_matrix.T
        # In the case of complete frames, orthonormality also guarantees spectral flatness
        if not np.allclose(gram_matrix, np.eye(len(kernels)), rtol=1e-5, atol=1e-5):
            raise ValueError(f"The provided filters are not orthonormal.\n - Gram matrix: {gram_matrix}")

        kernels = self._expand_kernels(kernels, num_dims=len(x_shape), axes=axes)

        super().__init__(x_shape=x_shape, kernels=kernels, pad_mode=pad_mode, backend=backend)

    @staticmethod
    def _expand_kernels(kernels: NDArray, num_dims: int, axes: Sequence[int] | NDArray | None) -> NDArray:
        kernel_shape = kernels.shape[1:]
        if axes is None:
            axes = np.arange(-len(kernel_shape), 0)
        axes = np.array(axes, ndmin=1, dtype=int)

        if len(axes) != len(kernel_shape):
            raise ValueError(
                f"Got {len(axes)} axes ({axes}), for kernels with {len(kernel_shape)} dimensions ({kernel_shape})."
            )
        if np.any(axes < -num_dims) or np.any(axes >= num_dims) or len(np.unique(axes % num_dims)) != len(axes):
            raise ValueError(f"The kernel axes {axes} are not compatible with {num_dims}-dimensional data.")

        # The kernels have size 1 along the axes over which they are not applied
        axes = axes % num_dims
        full_shape = np.ones(num_dims, dtype=int)
        full_shape[axes] = kernel_shape
        return kernels.transpose([0, *(np.argsort(axes) + 1)]).reshape([len(kernels), *full_shape])

    @property
    def frame_bound(self) -> int:
        """
        Return the frame bound, which is the number of pixels of each kernel.

        It is an upper bound of the eigenvalues of W^T W. For complete frames, they are all equal to it.

        Returns
        -------
        int
            The frame bound.
        """
        return int(np.prod(self.kernels_dir.shape[1:]))

    @property
    def is_complete(self) -> bool:
        """
        Return whether the frame is complete, i.e., whether there are as many kernels as pixels in each kernel.

        Returns
        -------
        bool
            Whether the frame is complete.
        """
        return self.num_filters == self.frame_bound


class BaseWaveletTransform(BaseTransform, ABC):
    """Base Wavelet transform."""

    axes: NDArrayInt
    wavelet: str
    labels: list[str]

    wlet_dec_filter_mult: NDArray
    wlet_rec_filter_mult: NDArray

    def _initialize_filter_bank(self) -> None:
        num_axes = len(self.axes)
        self.labels = [bin(x)[2:].zfill(num_axes).replace("0", "a").replace("1", "d") for x in range(1, 2**num_axes)]

        self.w = pywt.Wavelet(self.wavelet)  # type: ignore
        filt_bank_l1norm = np.linalg.norm(self.w.filter_bank, ord=1, axis=-1)
        self.wlet_dec_filter_mult = np.array(
            [(filt_bank_l1norm[0] ** lab.count("a")) * (filt_bank_l1norm[1] ** lab.count("d")) for lab in self.labels]
        )
        self.wlet_rec_filter_mult = np.array(
            [(filt_bank_l1norm[2] ** lab.count("a")) * (filt_bank_l1norm[3] ** lab.count("d")) for lab in self.labels]
        )


class TransformDecimatedWavelet(BaseWaveletTransform):
    """Decimated wavelet Transform operator."""

    def __init__(
        self,
        x_shape: ArrayLike | NDArray,
        wavelet: str,
        level: int,
        axes: ArrayLike | None = None,
        pad_on_demand: str = "edge",
    ):
        """
        Decimated wavelet Transform operator.

        Parameters
        ----------
        x_shape : ArrayLike
            Shape of the data to be wavelet transformed.
        wavelet : str
            Wavelet type.
        level : int
            Number of wavelet decomposition levels.
        axes : int or tuple of int, optional
            Axes along which to do the transform. Defaults to None.
        pad_on_demand : str, optional
            Padding type to fit the `2 ** level` shape requirements. Defaults to 'edge'.
            Options are all the `numpy.pad` padding modes.

        Raises
        ------
        ValueError
            If the pywavelets package is not available or its version is not adequate.
        """
        x_shape = np.array(x_shape, ndmin=1, dtype=int)

        if not has_pywt:
            raise ValueError("Cannot use Wavelet transform because pywavelets is not installed.")

        self.wavelet = wavelet
        self.level = level

        if axes is None:
            axes = np.arange(-len(x_shape), 0, dtype=int)
        self.axes = np.array(axes, ndmin=1, dtype=int)

        self.pad_on_demand = pad_on_demand

        self._initialize_filter_bank()

        num_axes = len(self.axes)

        self.dir_shape = x_shape

        self.sub_band_shapes = pywt.wavedecn_shapes(
            self.dir_shape, self.wavelet, mode=self.pad_on_demand, level=self.level, axes=self.axes
        )
        self.adj_shape = self.dir_shape.copy()
        for ax in self.axes:
            self.adj_shape[ax] = self.sub_band_shapes[0][ax] + np.sum(
                [self.sub_band_shapes[x]["d" * num_axes][ax] for x in range(1, self.level + 1)]
            )
        self.slicing_info = None

        super().__init__()

    def direct_dwt(self, x: NDArray) -> list:
        """
        Perform the direct wavelet transform.

        Parameters
        ----------
        x : NDArray
            Data to transform.

        Returns
        -------
        list
            Transformed data.
        """
        return pywt.wavedecn(x, wavelet=self.wavelet, axes=self.axes, mode=self.pad_on_demand, level=self.level)

    def inverse_dwt(self, y: list) -> NDArray:
        """
        Perform the inverse wavelet transform.

        Parameters
        ----------
        y : list
            Data to anti-transform.

        Returns
        -------
        NDArray
            Anti-transformed data.
        """
        rec = pywt.waverecn(y, wavelet=self.wavelet, axes=self.axes, mode=self.pad_on_demand)
        if not np.all(rec.shape == self.dir_shape):
            slices = [slice(0, s) for s in self.dir_shape]
            rec = rec[tuple(slices)]
        return rec

    def _op_direct(self, x: NDArray) -> NDArray:
        c = self.direct_dwt(x)
        y, self.slicing_info = pywt.coeffs_to_array(c, axes=self.axes)
        return y

    def _op_adjoint(self, x: NDArray) -> NDArray:
        if self.slicing_info is None:
            _ = self._op_direct(np.zeros(self.dir_shape))

        c = pywt.array_to_coeffs(x, self.slicing_info)
        return self.inverse_dwt(c)


class TransformStationaryWavelet(BaseWaveletTransform):
    """Stationary wavelet Transform operator."""

    def __init__(
        self,
        x_shape: ArrayLike,
        wavelet: str,
        level: int,
        axes: ArrayLike | None = None,
        pad_on_demand: str = "edge",
        normalized: bool = True,
    ):
        """Stationary wavelet Transform operator.

        Parameters
        ----------
        x_shape : ArrayLike
            The shape of the data to be wavelet transformed.
        wavelet : str
            The type of wavelet to use.
        level : int
            Number of wavelet decomposition levels.
        axes : int or tuple of int, optional
            Axes along which to perform the transform. Default is None.
        pad_on_demand : str, optional
            The padding type to fit the `2 ** level` shape requirements.
            Default is 'constant'. Options are all the `numpy.pad` padding modes.
        normalized : bool, optional
            Whether to use a normalized transform. Default is True.

        Raises
        ------
        ValueError
            If the pywavelets package is not available or its version is not adequate.
        """
        x_shape = np.array(x_shape, ndmin=1, dtype=int)

        if not has_pywt:
            raise ValueError("Cannot use Wavelet transform because pywavelets is not installed.")
        if not use_swtn:
            raise ValueError("Cannot use Wavelet transform because pywavelets is too old (<1.0.2).")

        self.wavelet = wavelet
        self.level = level
        self.normalized = normalized

        if axes is None:
            axes = np.arange(-len(x_shape), 0, dtype=int)
        self.axes = np.array(axes, ndmin=1, dtype=int)

        self.pad_on_demand = pad_on_demand

        self._initialize_filter_bank()

        self.dir_shape = x_shape
        if self.pad_on_demand is not None:
            alignment = 2**self.level
            x_axes = np.array(self.dir_shape)[np.array(self.axes)]
            self.pad_axes = (alignment - x_axes % alignment) % alignment

            adj_x_shape = cp.deepcopy(self.dir_shape)
            adj_x_shape[np.array(self.axes)] += self.pad_axes
        else:
            adj_x_shape = self.dir_shape
        self.adj_shape = np.array((self.level * (2 ** len(self.axes) - 1) + 1, *adj_x_shape))

        super().__init__()

    def direct_swt(self, x: NDArray) -> list:
        """
        Perform the direct wavelet transform.

        Parameters
        ----------
        x : NDArray
            Data to transform.

        Returns
        -------
        list
            Transformed data.
        """
        if self.pad_on_demand is not None and np.any(self.pad_axes):
            for ax in np.nonzero(self.pad_axes)[0]:
                pad_l = np.ceil(self.pad_axes[ax] / 2).astype(int)
                pad_h = np.floor(self.pad_axes[ax] / 2).astype(int)
                pad_width = [(0, 0)] * len(x.shape)
                pad_width[self.axes[ax]] = (pad_l, pad_h)
                x = np.pad(x, pad_width, mode=self.pad_on_demand)
        return pywt.swtn(x, wavelet=self.wavelet, axes=self.axes, norm=self.normalized, level=self.level, trim_approx=True)

    def inverse_swt(self, y: list) -> NDArray:
        """
        Perform the inverse wavelet transform.

        Parameters
        ----------
        y : list
            Data to anti-transform.

        Returns
        -------
        NDArray
            Anti-transformed data.
        """
        x = pywt.iswtn(y, wavelet=self.wavelet, axes=self.axes, norm=self.normalized)
        if self.pad_on_demand is not None and np.any(self.pad_axes):
            for ax in np.nonzero(self.pad_axes)[0]:
                pad_l = np.ceil(self.pad_axes[ax] / 2).astype(int)
                pad_h = np.floor(self.pad_axes[ax] / 2).astype(int)
                slices = [slice(None)] * len(x.shape)
                slices[self.axes[ax]] = slice(pad_l, x.shape[self.axes[ax]] - pad_h, 1)
                x = x[tuple(slices)]
        return x

    def _op_direct(self, x: NDArray) -> NDArray:
        y = self.direct_swt(x)
        y = [y[0]] + [y[lvl][x] for lvl in range(1, self.level + 1) for x in self.labels]
        return np.array(y)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        def get_lvl_pos(lvl):
            return (lvl - 1) * (2 ** len(self.axes) - 1) + 1

        y = [x[0]] + [
            {k: x[ii_lbl + get_lvl_pos(lvl), ...] for ii_lbl, k in enumerate(self.labels)} for lvl in range(1, self.level + 1)
        ]
        return self.inverse_swt(y)


class TransformGradient(BaseTransform):
    """
    Gradient operator.

    Parameters
    ----------
    x_shape : ArrayLike
        Shape of the data to be transformed.
    axes : ArrayLike | None, optional
        Axes along which to do the gradient. The default is None.
    pad_mode : str, optional
        Padding mode of the gradient. The default is "edge".
    """

    def __init__(self, x_shape: ArrayLike, axes: ArrayLike | None = None, pad_mode: str = "edge"):
        x_shape = np.array(x_shape, ndmin=1, dtype=int)

        if axes is None:
            axes = np.arange(-len(x_shape), 0, dtype=int)
        self.axes = np.array(axes, ndmin=1, dtype=int)
        self.ndims = len(x_shape)

        self.pad_mode = pad_mode.lower()

        self.dir_shape = x_shape
        self.adj_shape = np.array((len(self.axes), *self.dir_shape), ndmin=1, dtype=int)

        super().__init__()

    def gradient(self, x: NDArray) -> NDArray:
        """
        Compute the gradient.

        Parameters
        ----------
        x : NDArray
            Input data.

        Returns
        -------
        NDArray
            Gradient of data.
        """
        d = [np.array([])] * len(self.axes)
        for ii, ax in enumerate(self.axes):
            padding = np.zeros((self.ndims, 2), dtype=int)
            padding[ax, 1] = 1
            temp_x = np.pad(x, padding, mode=self.pad_mode)  # type: ignore
            d[ii] = np.diff(temp_x, n=1, axis=ax)
        return np.stack(d, axis=0)

    def divergence(self, x: NDArray) -> NDArray:
        """
        Compute the divergence - transpose of gradient.

        Parameters
        ----------
        x : NDArray
            Input data.

        Returns
        -------
        NDArray
            Divergence of data.
        """
        d = [np.array([])] * len(self.axes)
        for ii, ax in enumerate(self.axes):
            padding = np.zeros((self.ndims, 2), dtype=int)
            padding[ax, 0] = 1
            temp_x = np.pad(x[ii, ...], padding, mode=self.pad_mode)  # type: ignore
            d[ii] = np.diff(temp_x, n=1, axis=ax)
        return np.sum(np.stack(d, axis=0), axis=0)

    def _op_direct(self, x: NDArray) -> NDArray:
        return self.gradient(x)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return -self.divergence(x)


class TransformFourier(BaseTransform):
    """Fourier transform operator."""

    def __init__(self, x_shape: ArrayLike, axes: ArrayLike | None = None):
        """
        Fourier transform.

        Parameters
        ----------
        x_shape : ArrayLike
            Shape of the data to be Fourier transformed.
        axes : ArrayLike | None, optional
            Axes along which to do the Fourier transform.

        Returns
        -------
        None
        """
        x_shape = np.array(x_shape, ndmin=1, dtype=int)

        if axes is None:
            axes = np.arange(-len(x_shape), 0, dtype=int)
        self.axes = np.array(axes, ndmin=1, dtype=int)
        self.ndims = len(x_shape)

        self.dir_shape = x_shape
        self.adj_shape = np.array((2, *self.dir_shape), ndmin=1, dtype=int)

        super().__init__()

    def fft(self, x: NDArray) -> NDArray:
        """
        Compute the fft.

        Parameters
        ----------
        x : NDArray
            Input data.

        Returns
        -------
        NDArray
            FFT of data.
        """
        d = np.empty(self.adj_shape, dtype=x.dtype)
        x_f = np.fft.fftn(x, axes=tuple(self.axes), norm="ortho")
        d[0, ...] = x_f.real
        d[1, ...] = x_f.imag
        return d

    def ifft(self, x: NDArray) -> NDArray:
        """Compute the inverse of the fft.

        Parameters
        ----------
        x : NDArray
            Input data.

        Returns
        -------
        NDArray
            iFFT of data.
        """
        d = x[0, ...] + 1j * x[1, ...]
        return np.fft.ifftn(d, axes=tuple(self.axes), norm="ortho").real

    def _op_direct(self, x: NDArray) -> NDArray:
        return self.fft(x)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return self.ifft(x)


class TransformLaplacian(BaseTransform):
    """
    Laplacian transform operator.

    Parameters
    ----------
    x_shape : ArrayLike
        Shape of the data to be transformed.
    axes : ArrayLike, optional
        Axes along which to do the Laplacian. The default is None.
    pad_mode : str, optional
        Padding mode of the Laplacian. The default is "edge".
    """

    def __init__(self, x_shape: ArrayLike, axes: ArrayLike | None = None, pad_mode: str = "edge"):
        x_shape = np.array(x_shape, ndmin=1, dtype=int)

        if axes is None:
            axes = np.arange(-len(x_shape), 0, dtype=int)
        self.axes = np.array(axes, ndmin=1, dtype=int)
        self.ndims = len(x_shape)

        self.pad_mode = pad_mode.lower()

        self.dir_shape = x_shape
        self.adj_shape = x_shape

        super().__init__()

    def laplacian(self, x: NDArray) -> NDArray:
        """Compute the laplacian.

        Parameters
        ----------
        x : NDArray
            Input data.

        Returns
        -------
        NDArray
            Laplacian of the input data.
        """
        d = [np.array([])] * len(self.axes)
        for ii, ax in enumerate(self.axes):
            padding = np.zeros((self.ndims, 2), dtype=int)
            padding[ax, :] = 1
            temp_x = np.pad(x, padding, mode=self.pad_mode)  # type: ignore
            d[ii] = np.diff(temp_x, n=2, axis=ax)
        return np.sum(d, axis=0)

    def _op_direct(self, x: NDArray) -> NDArray:
        return self.laplacian(x)

    def _op_adjoint(self, x: NDArray) -> NDArray:
        return self.laplacian(x)


class TransformSVD(BaseTransform):
    """Singular value decomposition based decomposition operator."""

    U: NDArray | None
    Vt: NDArray | None

    rescale: bool

    def __init__(
        self,
        x_shape: ArrayLike,
        axes_rows: int | Sequence[int] | NDArray = (0,),
        axes_cols: int | Sequence[int] | NDArray = (-1,),
        rescale: bool = False,
    ):
        """
        Singular value decomposition operator.

        The SVD decomposition will be done over the flattened rows vs flatted cols.
        This means that the channels should always be the rows (expected to be only
        one dimension, usually), while the volume dimensions should always be the
        columns (expected to be the last two or three dimensions).

        Parameters
        ----------
        x_shape : numpy.array_like
            Shape of the data to be wavelet transformed.
        axes_rows : tuple of int, optional
            Axes expanded in rows of the SVD. Defaults to (0, ).
        axes_cols : tuple of int, optional
            Axes expanded in cols of the SVD. Defaults to (-1, ).

        Raises
        ------
        IndexError
            In case the axes are outside the range.
        """
        self.dir_shape = np.array(x_shape, ndmin=1, dtype=int)

        self.axes_rows = np.array(axes_rows, ndmin=1) % len(self.dir_shape)
        self.axes_cols = np.array(axes_cols, ndmin=1) % len(self.dir_shape)

        # Dimensions to decompose
        self.append_dims = np.concatenate((self.axes_rows, self.axes_cols)).astype(int)
        # Dimensions to NOT decompose
        temp_dims = np.arange(len(self.dir_shape), dtype=int)
        self.invariant_dims = np.delete(temp_dims, self.append_dims)
        self.invariant_dims_shape = self.dir_shape[self.invariant_dims]

        # Transpose operation to prepare data for decomposition
        self.fwd_transpose = np.concatenate((self.invariant_dims, self.append_dims))
        # Transpose operation to recover data after re-composition
        self.bwd_transpose = np.argsort(self.fwd_transpose)

        self.axes_rows_shape = self.dir_shape[self.axes_rows]
        self.axes_cols_shape = self.dir_shape[self.axes_cols]
        self.axes_rows_size = (np.prod(self.axes_rows_shape),)
        self.axes_cols_size = (np.prod(self.axes_cols_shape),)

        # Reshape operation to prepare data for decomposition
        self.fwd_shape = np.concatenate((self.invariant_dims_shape, self.axes_rows_size, self.axes_cols_size))
        # Reshape operation to recover data after re-composition
        self.bwd_shape = np.concatenate((self.invariant_dims_shape, self.axes_rows_shape, self.axes_cols_shape))

        self.adj_shape = np.concatenate((self.invariant_dims_shape, np.fmin(self.axes_rows_size, self.axes_cols_size)))

        self.U = None
        self.Vt = None

        self.rescale = rescale

        super().__init__()

    def direct_svd(self, x: NDArray):
        """
        Performs the SVD decomposition.

        Parameters
        ----------
        x : NDArray
            Data to transform.

        Returns
        -------
        tuple(U, s, Vt)
            Transformed data.
        """
        return np.linalg.svd(x, full_matrices=False, compute_uv=True)

    def inverse_svd(self, U: NDArray, s: NDArray, Vt: NDArray) -> NDArray:
        """
        Performs the inverse SVD decomposition.

        Parameters
        ----------
        U : NDArray
            Rows of the SVD decomposition.
        s : NDArray
            Singular values.
        Vt : NDArray
            Columns of the SVD decomposition.

        Returns
        -------
        NDArray
            Anti-transformed data.
        """
        return np.matmul(U, s[..., None] * Vt)

    def _op_direct(self, x: NDArray) -> NDArray:
        x = np.transpose(x, self.fwd_transpose)
        x = np.reshape(x, self.fwd_shape)

        self.U, s, self.Vt = self.direct_svd(x)

        if self.rescale:
            s /= np.sqrt(self.Vt.shape[-1] * self.U.shape[-2])
            self.Vt *= np.sqrt(self.Vt.shape[-1])
            self.U *= np.sqrt(self.U.shape[-2])

        return s

    def _op_adjoint(self, x: NDArray) -> NDArray:
        if self.U is None or self.Vt is None:
            raise ValueError("Operator not initialized!")

        y = self.inverse_svd(self.U, x, self.Vt)

        y = np.reshape(y, self.bwd_shape)
        return np.transpose(y, self.bwd_transpose)


if __name__ == "__main__":
    test_vol = np.zeros((10, 10), dtype=np.float32)

    H = TransformStationaryWavelet(test_vol.shape, "db1", 2)
    Htw = H.T.explicit()
    Hw = H.explicit()

    D = TransformGradient(test_vol.shape)
    Dg = D.explicit()
