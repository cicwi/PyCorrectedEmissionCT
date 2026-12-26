"""Tests for the filterbank convolution operators in `corrct.operators`."""

import numpy as np
import pytest
import scipy.signal as spsig
from numpy.typing import NDArray

from corrct.operators import BaseTransformConvolution, TransformConvolution, TransformConvolutionTightFrame, __has_torch__

BACKENDS = [pytest.param("torch", marks=pytest.mark.skipif(not __has_torch__, reason="PyTorch is not available")), "scipy"]
PAD_MODES = ["constant", "edge", "reflect", "symmetric", "wrap"]


def create_complete_frame(kernel_size: int, num_dims: int = 2) -> NDArray:
    """Create a complete set of random orthonormal kernels, where the first one is the constant kernel."""
    num_kernels = kernel_size**num_dims

    kernels = np.random.default_rng(0).standard_normal((num_kernels, num_kernels))
    kernels[:, 0] = 1
    kernels, _ = np.linalg.qr(kernels)
    return kernels.T.reshape([num_kernels, *[kernel_size] * num_dims])


@pytest.fixture(params=[2, 3, 4, 5])
def kernels(request) -> NDArray:
    return create_complete_frame(request.param)


@pytest.fixture
def image() -> NDArray:
    # The non-square shape detects swapped axes
    return np.random.default_rng(1).standard_normal((32, 28))


@pytest.mark.parametrize("num_dims", [1, 2, 3])
@pytest.mark.parametrize("kernel_size", [2, 3, 4])
def test_frame_completeness(num_dims, kernel_size):
    """Test the creation of complete and incomplete frames."""
    frame = create_complete_frame(kernel_size, num_dims)
    x_shape = [12] * num_dims

    op = TransformConvolutionTightFrame(x_shape, frame, backend="scipy")
    assert op.is_complete
    assert op.frame_bound == len(frame)
    assert tuple(op.adj_shape) == (len(frame), *x_shape)

    op = TransformConvolutionTightFrame(x_shape, frame[1:], backend="scipy")
    assert not op.is_complete
    assert op.frame_bound == len(frame)
    # The filter axis should be there also when there is only one filter (i.e., kernel_size=2, num_dims=1)
    assert tuple(op.adj_shape) == (len(frame) - 1, *x_shape)
    assert op(np.ones(x_shape)).shape == tuple(op.adj_shape)


def test_invalid_kernels(kernels):
    """Test that we refuse invalid kernels, axes, and backends."""
    with pytest.raises(ValueError, match="orthonormal"):
        TransformConvolutionTightFrame((32, 32), kernels * 2)
    with pytest.raises(ValueError, match="orthonormal"):
        TransformConvolutionTightFrame((32, 32), np.concatenate((kernels, kernels[:1])))
    with pytest.raises(ValueError, match="axes"):
        TransformConvolutionTightFrame((32, 32), kernels, axes=(0,))
    with pytest.raises(ValueError, match="axes"):
        TransformConvolutionTightFrame((32, 32), kernels, axes=(1, -1))
    with pytest.raises(ValueError, match="axes"):
        TransformConvolutionTightFrame((32,), kernels)
    with pytest.raises(ValueError, match="backend"):
        TransformConvolutionTightFrame((32, 32), kernels, backend="unknown")  # type: ignore


@pytest.mark.parametrize("backend", BACKENDS)
def test_direct_reference(kernels, image, backend):
    """Test the direct operation against SciPy's convolution with zero-padding."""
    op = TransformConvolutionTightFrame(image.shape, kernels, pad_mode="constant", backend=backend)

    shift = tuple(slice((k - 1) // 2, (k - 1) // 2 + s) for k, s in zip(kernels.shape[1:], image.shape))
    reference = np.stack([spsig.convolve(image, k, mode="full")[shift] for k in kernels])

    assert np.allclose(op(image), reference, atol=1e-5)


@pytest.mark.skipif(not __has_torch__, reason="PyTorch is not available")
@pytest.mark.parametrize("pad_mode", PAD_MODES)
def test_backend_consistency(kernels, image, pad_mode):
    """Test that the backends give the same results, including at the borders."""
    op_torch = TransformConvolutionTightFrame(image.shape, kernels, pad_mode=pad_mode, backend="torch")
    op_scipy = TransformConvolutionTightFrame(image.shape, kernels, pad_mode=pad_mode, backend="scipy")

    coeffs = op_scipy(image)
    assert np.allclose(op_torch(image), coeffs, atol=1e-5)

    # The computations are in single precision, and the result scales with the frame bound
    assert np.allclose(op_torch.T(coeffs), op_scipy.T(coeffs), atol=1e-5 * op_scipy.frame_bound)


@pytest.mark.parametrize("pad_mode", ["constant", "wrap"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_adjointness(kernels, image, backend, pad_mode):
    """Test that <W x, y> == <x, W^T y>, for the padding modes that guarantee it."""
    op = TransformConvolutionTightFrame(image.shape, kernels, pad_mode=pad_mode, backend=backend)

    coeffs = np.random.default_rng(2).standard_normal(op.adj_shape)
    dir_coeffs = op(image)

    mismatch = np.vdot(dir_coeffs, coeffs) - np.vdot(image, op.T(coeffs))
    assert np.abs(mismatch) < 1e-6 * np.linalg.norm(dir_coeffs) * np.linalg.norm(coeffs)


@pytest.mark.parametrize("pad_mode", PAD_MODES)
@pytest.mark.parametrize("backend", BACKENDS)
def test_reconstruction(kernels, image, backend, pad_mode):
    """Test that W^T W == N I for complete frames."""
    op = TransformConvolutionTightFrame(image.shape, kernels, pad_mode=pad_mode, backend=backend)
    recovered = op.T(op(image)) / op.frame_bound

    if pad_mode == "wrap":
        valid = (slice(None), slice(None))
    else:
        border = kernels.shape[-1] - 1
        valid = (slice(border, -border), slice(border, -border))
    assert np.allclose(recovered[valid], image[valid], atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_axes(backend):
    """Test applying 2D kernels to 3D volumes."""
    # These kernels are not symmetric, so they detect flipped or swapped axes
    kernels = create_complete_frame(3)[1:]
    volume = np.random.default_rng(1).standard_normal((5, 16, 12))

    op_2d = TransformConvolutionTightFrame(volume.shape[1:], kernels, backend=backend)
    reference = np.stack([op_2d(v) for v in volume], axis=1)
    reference_adj = np.stack([op_2d.T(reference[:, ii]) for ii in range(len(volume))], axis=0)

    # By default, we use the last axes
    op_3d = TransformConvolutionTightFrame(volume.shape, kernels, backend=backend)
    assert np.allclose(op_3d(volume), reference, atol=1e-5)
    assert np.allclose(op_3d.T(reference), reference_adj, atol=1e-4)
    assert op_3d.frame_bound == op_2d.frame_bound

    # Slices along the last axis, and kernel axes in reversed order
    volume_t = volume.transpose()
    op_3d = TransformConvolutionTightFrame(volume_t.shape, kernels, backend=backend, axes=(1, 0))
    assert np.allclose(op_3d(volume_t), reference.transpose([0, 3, 2, 1]), atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_absolute(image, backend):
    """Test that the absolute value of the operators preserves their other properties."""
    kernel = np.array([[-1.0, 2.0, -1.0]])
    op = TransformConvolution(image.shape, kernel, pad_mode="wrap", is_symm=False, backend=backend)
    op_abs = op.absolute()

    assert isinstance(op_abs, TransformConvolution)
    assert (op_abs.pad_mode, op_abs.is_symm, op_abs.backend) == (op.pad_mode, op.is_symm, op.backend)
    assert np.allclose(op_abs(np.ones_like(image)), 4)
    assert np.allclose(op(np.ones_like(image)), 0), "The original operator should not change"

    op_bank = BaseTransformConvolution(image.shape, np.stack((kernel, -kernel)), pad_mode="wrap", backend=backend)
    assert np.allclose(op_bank.absolute()(np.ones_like(image)), 4)
    # The absolute value of the adjoint should still be the adjoint
    assert np.allclose(op_bank.T.absolute()(np.ones(op_bank.adj_shape)), 8)


@pytest.fixture(params=[32, 128, 1024])
def image_benchmark(request) -> NDArray:
    return np.random.default_rng(1).standard_normal((request.param, request.param))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("operation", ["direct", "adjoint"])
def test_performance_benchmark(request: pytest.FixtureRequest, kernels, image_benchmark, operation, backend):
    """Benchmark the backends. It requires `pytest-benchmark`."""
    try:
        benchmark = request.getfixturevalue("benchmark")
    except pytest.FixtureLookupError:
        pytest.skip("benchmark fixture not available")

    op = TransformConvolutionTightFrame(image_benchmark.shape, kernels, backend=backend)

    benchmark.group = f"{operation} - {kernels.shape[1:]} kernels - {image_benchmark.shape} image"
    if operation == "direct":
        benchmark(op, image_benchmark)
    else:
        benchmark(op.T, op(image_benchmark))
