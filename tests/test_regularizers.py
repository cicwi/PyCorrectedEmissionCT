#!/usr/bin/env python3
"""
Test `corrct.regularizers` package.

@author: Nicola VIGANÒ, Computational Imaging group, CWI, The Netherlands,
and ESRF - The European Synchrotron, Grenoble, France
"""

import warnings

import numpy as np
import pytest

from corrct import data_terms, operators, regularizers, solvers, testing

eps = np.finfo(np.float32).eps


@pytest.fixture(scope="class")
def bootstrap_base(request):
    test_vols_shape = (100, 100, 10)
    cls = request.cls
    cls.vol_rand_2d = np.fmin(np.random.rand(*test_vols_shape[:2]) + eps, 1)
    cls.vol_rand_3d = np.fmin(np.random.rand(*test_vols_shape) + eps, 1)


@pytest.mark.usefixtures("bootstrap_base")
class TestRegularizers:
    """Tests for the regularizers in `corrct.regularizers` package."""

    def _test_Regularizer_l1(self, vol):
        weight = 0.5
        reg = regularizers.Regularizer_l1(weight)

        tau = reg.initialize_sigma_tau(vol)
        assert tau == 1

        dual = reg.initialize_dual()
        assert np.all(dual.shape == vol.shape)
        assert np.all(dual == 0)

        copy_dual = dual.copy()
        reg.update_dual(dual, vol)
        assert not np.all(dual == copy_dual)

        assert np.all(dual == vol)

        dual += weight / 2
        copy_dual = dual.copy()
        reg.apply_proximal_dual(dual)
        assert np.all(np.isclose(dual, np.fmin(weight, copy_dual)))

        dual = copy_dual - weight * 2
        copy_dual = dual.copy()
        reg.apply_proximal_dual(dual)
        assert np.all(np.isclose(dual, np.fmax(-weight, copy_dual)))

        upd = reg.compute_update_primal(dual)
        assert np.all(np.isclose(dual, upd))

    def _test_Regularizer_l1swl(self, vol):
        weight = 0.5
        ndims = len(vol.shape)
        level = 2
        reg = regularizers.Regularizer_l1swl(weight, "db1", level, ndims=ndims, min_approx=True)

        reg.initialize_sigma_tau(vol)

        dual = reg.initialize_dual()
        assert np.all(dual.shape[1:] == testing.roundup_to_pow2(vol.shape, level))
        assert dual.shape[0] == ((2**ndims - 1) * level + 1)
        assert np.all(dual == 0)

        copy_dual = dual.copy()
        reg.update_dual(dual, vol)
        sigma_shape = [-1] + [1] * (len(reg.op.adj_shape) - 1)
        assert np.all(np.isclose(dual, copy_dual + reg.op(vol) * np.reshape(reg.sigma, sigma_shape)))

        upd = reg.compute_update_primal(dual)
        assert np.all(np.isclose(upd, reg.op.T(dual)))

        copy_dual = dual.copy()
        reg.apply_proximal_dual(dual)
        assert np.all(np.isclose(dual, np.fmax(np.fmin(weight, copy_dual), -weight)))

    def _test_Regularizer_TV(self, vol):
        weight = 0.5
        ndims = len(vol.shape)
        reg = regularizers.Regularizer_Grad(weight, ndims=ndims)

        tau = reg.initialize_sigma_tau(vol)
        assert tau == (2 * ndims)

        dual = reg.initialize_dual()
        assert np.all(dual.shape[1:] == vol.shape)
        assert dual.shape[0] == ndims
        assert np.all(dual == 0)

        copy_dual = dual.copy()
        reg.update_dual(dual, vol)
        assert np.all(np.isclose(dual, copy_dual + reg.op(vol) / 2))

        dual = np.random.random(dual.shape)
        upd = reg.compute_update_primal(dual)
        assert np.all(np.isclose(reg.op.T(dual), upd))

    def _test_Regularizer_lap(self, vol):
        weight = 0.25
        ndims = len(vol.shape)
        reg = regularizers.Regularizer_lap(weight, ndims=ndims)

        tau = reg.initialize_sigma_tau(vol)
        assert tau == (4 * ndims)

        dual = reg.initialize_dual()
        assert np.all(dual.shape == vol.shape)
        assert np.all(dual == 0)

        copy_dual = dual.copy()
        reg.update_dual(dual, vol)
        assert np.all(np.isclose(dual, copy_dual + reg.op(vol) / 4))

        dual = np.random.random(dual.shape)
        upd = reg.compute_update_primal(dual)
        assert np.all(np.isclose(reg.op.T(dual), upd))

    def test_000_Regularizer_l1_2D(self):
        """Test l1-min regularizer in 2D."""
        self._test_Regularizer_l1(self.vol_rand_2d)

    def test_001_Regularizer_l1_3D(self):
        """Test l1-min regularizer in 3D."""
        self._test_Regularizer_l1(self.vol_rand_3d)

    def test_002_Regularizer_l1swl_2D(self):
        """Test l1-min wavelet regularizer in 2D."""
        self._test_Regularizer_l1swl(self.vol_rand_2d)

    def test_003_Regularizer_l1swl_3D(self):
        """Test l1-min wavelet regularizer in 3D."""
        self._test_Regularizer_l1swl(self.vol_rand_3d)

    def test_004_Regularizer_TV_2D(self):
        """Test TV regularizer in 2D."""
        self._test_Regularizer_TV(self.vol_rand_2d)

    def test_005_Regularizer_TV_3D(self):
        """Test TV regularizer in 3D."""
        self._test_Regularizer_TV(self.vol_rand_3d)

    def test_004_Regularizer_lap_2D(self):
        """Test l1-min laplacian regularizer in 2D."""
        self._test_Regularizer_lap(self.vol_rand_2d)

    def test_005_Regularizer_lap_3D(self):
        """Test l1-min laplacian regularizer in 3D."""
        self._test_Regularizer_lap(self.vol_rand_3d)


def test_group_soft_threshold():
    """Test the group soft-threshold against the optimality conditions of the proximal it implements."""
    rng = np.random.default_rng(0)
    values = rng.standard_normal((6, 1000)) * 10 ** rng.uniform(-3, 1, 1000)
    threshold = np.array([0, 0.01, 0.1, 0.5, 1, 2])[:, None]

    result = values.copy()
    data_terms._group_soft_threshold(result, threshold)

    norms = np.linalg.norm(threshold * result, axis=0)
    is_zero = norms == 0
    assert np.any(is_zero) and not np.all(is_zero), "The test should cover both cases"

    assert np.allclose((result + threshold**2 * result / np.fmax(norms, 1e-30))[:, ~is_zero], values[:, ~is_zero])
    assert np.all(np.linalg.norm(values[1:, is_zero] / threshold[1:], axis=0) <= 1)
    assert np.allclose(result[0], values[0]), "Values with null threshold should not change"


@pytest.fixture(scope="class")
def bootstrap_tpf(request):
    cls = request.cls
    rng = np.random.default_rng(0)

    filters = rng.standard_normal((9, 9))
    filters[:, 0] = 1
    cls.filters = np.linalg.qr(filters)[0].T.reshape((9, 3, 3))  # The first filter is the constant one

    cls.clean = np.zeros((24, 20), dtype=np.float32) + 2
    cls.clean[6:16, 5:14] += 1
    cls.noisy = cls.clean + 0.2 * rng.standard_normal(cls.clean.shape).astype(np.float32)
    cls.weights = np.linspace(0, 0.05, 9)


@pytest.mark.usefixtures("bootstrap_tpf")
class TestRegularizerTPF:
    """Tests for the tight Parseval frame regularizer."""

    def _denoise(self, reg, solver_class=solvers.PDHG, img=None, iterations=1000):
        img = self.noisy if img is None else img
        A = operators.TransformDiagonalScaling(img.shape, np.float32(1))
        return solver_class(regularizer=reg, leave_progress=False)(A, img, iterations)[0]

    def _objective(self, x, weights, is_group):
        W = operators.TransformConvolutionTightFrame(x.shape, self.filters, pad_mode="wrap")
        coeffs = W(x) * weights[:, None, None]
        reg_val = np.linalg.norm(coeffs, axis=0).sum() if is_group else np.abs(coeffs).sum()
        return np.sum((x - self.noisy) ** 2) / 2 + reg_val

    def test_000_min_approx(self):
        """Test the handling of the weight of the constant filter."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            # One weight for all filters: no warning, because the user did not ask to regularize that specific filter
            reg = regularizers.Regularizer_TPF(0.5, self.filters)
            assert reg.weight[0] == 0 and np.all(reg.weight[1:] == 0.5)
            # The position of the constant filter should not matter
            reg = regularizers.Regularizer_TPF(0.5, self.filters[::-1])
            assert reg.weight[-1] == 0 and np.all(reg.weight[:-1] == 0.5)

            reg = regularizers.Regularizer_TPF(self.weights, self.filters)
            assert np.allclose(reg.weight, self.weights)
            reg = regularizers.Regularizer_TPF(self.weights + 1, self.filters, min_approx=True)
            assert np.allclose(reg.weight, self.weights + 1)

        with pytest.warns(UserWarning, match="min_approx"):
            reg = regularizers.Regularizer_TPF(self.weights + 1, self.filters)
        assert reg.weight[0] == 0 and np.allclose(reg.weight[1:], self.weights[1:] + 1)

        no_constant = np.linalg.qr(np.random.default_rng(0).standard_normal((9, 9)))[0].reshape((9, 3, 3))
        with pytest.warns(UserWarning, match="no constant filter"):
            regularizers.Regularizer_TPF(0.5, no_constant)

        with pytest.raises(ValueError, match="weight per filter"):
            regularizers.Regularizer_TPF(np.ones(4), self.filters)

    @pytest.mark.parametrize("reg_class", [regularizers.Regularizer_l1TPF, regularizers.Regularizer_l21TPF])
    def test_001_dual(self, reg_class):
        """Test the constraints on the dual."""
        reg = reg_class(self.weights, self.filters)
        assert reg.initialize_sigma_tau(self.noisy) == 9

        # The operator norm does not depend on the number of filters
        reg_partial = reg_class(0.5, self.filters[1:4])
        assert reg_partial.initialize_sigma_tau(self.noisy) == 9

        dual = reg.initialize_dual()
        assert dual.shape == (9, *self.noisy.shape)

        reg.update_dual(dual, self.noisy * 100)
        reg.apply_proximal_dual(dual)
        assert np.all(dual[0] == 0), "The constant filter has null weight"
        dual_norm = np.abs(dual[1:]) / self.weights[1:, None, None]
        if reg_class is regularizers.Regularizer_l21TPF:
            dual_norm = np.linalg.norm(dual_norm, axis=0)
        assert dual_norm.max() == pytest.approx(1, rel=1e-4)
        assert reg.compute_update_primal(dual).shape == self.noisy.shape

    @pytest.mark.parametrize("reg_class", [regularizers.Regularizer_l1TPF, regularizers.Regularizer_l21TPF])
    def test_002_proximal_primal(self, reg_class):
        """Test the basic properties of the primal proximal."""
        reg = reg_class(0.05, self.filters)
        reg.initialize_sigma_tau(self.noisy)

        # No threshold => No change, including the borders
        x = self.noisy.copy()
        reg.apply_proximal_primal(x, 0.0)
        assert np.allclose(x, self.noisy, atol=1e-5)

        # Constant images should not be affected, by default
        x = np.full_like(self.noisy, 3)
        reg.apply_proximal_primal(x, 1.0)
        assert np.allclose(x, 3, atol=1e-4)

        reg_approx = reg_class(0.05, self.filters, min_approx=True)
        reg_approx.initialize_sigma_tau(self.noisy)
        reg_approx.apply_proximal_primal(x, 1.0)
        assert np.all(x < 2.9)

        mask = np.zeros_like(self.noisy)
        mask[:, :10] = 1
        reg_mask = reg_class(0.05, self.filters, upd_mask=mask)
        reg_mask.initialize_sigma_tau(self.noisy)
        x = self.noisy.copy()
        reg_mask.apply_proximal_primal(x, 1.0)
        assert np.array_equal(x[:, 10:], self.noisy[:, 10:])
        assert not np.allclose(x[:, :10], self.noisy[:, :10])

    def test_003_proximal_primal_incomplete(self):
        """Test that the primal proximal, and thus FISTA, requires a complete frame."""
        reg = regularizers.Regularizer_TPF(0.05, self.filters[1:])
        with pytest.raises(ValueError, match="not initialized"):
            reg.apply_proximal_primal(self.noisy.copy(), 1.0)

        with pytest.raises(ValueError, match="complete frame"):
            self._denoise(reg, solvers.FISTA, iterations=2)

    @pytest.mark.parametrize("reg_class", [regularizers.Regularizer_l1TPF, regularizers.Regularizer_l21TPF])
    @pytest.mark.parametrize("per_filter", [True, False])
    def test_004_solvers(self, reg_class, per_filter):
        """Test that PDHG finds the minimum of the objective function, and that FISTA gets close to it."""
        is_group = reg_class is regularizers.Regularizer_l21TPF
        weights = self.weights if per_filter else np.array([0, *[0.02] * 8])

        def create_reg(ind=slice(None)):
            return reg_class(weights[ind], self.filters[ind], pad_on_demand="wrap")

        x_pdhg = self._denoise(create_reg())
        x_fista = self._denoise(create_reg(), solvers.FISTA, iterations=200)

        obj_noisy = self._objective(self.noisy, weights, is_group)
        obj_pdhg = self._objective(x_pdhg, weights, is_group)
        obj_fista = self._objective(x_fista, weights, is_group)
        assert obj_pdhg < obj_noisy

        # Local optimality of PDHG
        rng = np.random.default_rng(0)
        for direction in (x_fista - x_pdhg, self.noisy - x_pdhg, self.clean - x_pdhg, rng.standard_normal(x_pdhg.shape) / 10):
            for step in (1e-2, 1e-1, 1):
                assert obj_pdhg <= self._objective(x_pdhg + step * direction, weights, is_group) + 1e-4 * obj_pdhg

        # FISTA uses an approximated proximal
        assert (obj_fista - obj_pdhg) < 0.2 * (obj_noisy - obj_pdhg)

        for x in (x_pdhg, x_fista):
            assert np.linalg.norm(x - self.clean) < 0.8 * np.linalg.norm(self.noisy - self.clean)
            assert x.mean() == pytest.approx(self.noisy.mean(), abs=1e-3)

        # Not regularizing the constant filter should be the same as not having it
        assert np.allclose(x_pdhg, self._denoise(create_reg(slice(1, None))), atol=1e-4)

    @pytest.mark.parametrize("solver_class", [solvers.PDHG, solvers.FISTA])
    def test_005_axes(self, solver_class):
        """Test the regularization of volumes with 2D filters."""
        volume = np.stack((self.noisy, self.noisy[::-1] + 1), axis=-1)

        reg = regularizers.Regularizer_TPF(0.02, self.filters, axes=(0, 1))
        x_vol = self._denoise(reg, solver_class, img=volume, iterations=50)

        for ii in range(volume.shape[-1]):
            x_img = self._denoise(regularizers.Regularizer_TPF(0.02, self.filters), solver_class, volume[..., ii], 50)
            assert np.allclose(x_vol[..., ii], x_img, atol=1e-3)

    def test_006_aliases(self):
        """Test that the aliases use the right norms."""
        norms = {
            regularizers.Regularizer_l1TPF(0.1, self.filters): data_terms.DataFidelity_l1,
            regularizers.Regularizer_l21TPF(0.1, self.filters): data_terms.DataFidelity_l21,
            regularizers.Regularizer_HubTPF(0.1, self.filters, huber_size=0.1): data_terms.DataFidelity_Huber,
            regularizers.Regularizer_TPF(0.1, self.filters): data_terms.DataFidelity_l1,
        }
        for reg, norm_class in norms.items():
            assert type(reg.norm) is norm_class
            assert isinstance(reg, regularizers.Regularizer_TPF)
        assert len({reg.info() for reg in norms}) == len(norms)

        with pytest.raises(TypeError, match="l1-norm"):
            regularizers.Regularizer_TPF(0.1, self.filters, norm=data_terms.DataFidelity_l2())  # type: ignore

    def test_007_huber(self):
        """Test that the Huber norm converges to the l1-norm, and that it is refused by FISTA."""
        x_l1 = self._denoise(regularizers.Regularizer_l1TPF(0.02, self.filters))
        diffs = []
        for huber_size in (1.0, 1e-4):
            x_hub = self._denoise(regularizers.Regularizer_HubTPF(0.02, self.filters, huber_size=huber_size))
            assert np.all(np.isfinite(x_hub))
            diffs.append(np.abs(x_l1 - x_hub).max())
        assert diffs[1] < 2e-3 < diffs[0]

        with pytest.raises(NotImplementedError, match="PDHG"):
            self._denoise(regularizers.Regularizer_HubTPF(0.02, self.filters, huber_size=0.1), solvers.FISTA, iterations=2)

    def test_008_filters_dependence(self):
        """Test when the solution depends on the filters: The l21-norm requires different weights for each filter."""
        other = np.random.default_rng(3).standard_normal((9, 9))
        other[:, 0] = 1
        other = np.linalg.qr(other)[0].T.reshape((9, 3, 3))

        def max_diff(reg_class, weight):
            x_1, x_2 = [self._denoise(reg_class(weight, f), iterations=300) for f in (self.filters, other)]
            return np.abs(x_1 - x_2).max()

        assert max_diff(regularizers.Regularizer_l21TPF, 0.02) < 1e-4
        assert max_diff(regularizers.Regularizer_l21TPF, self.weights) > 1e-2
        assert max_diff(regularizers.Regularizer_l1TPF, 0.02) > 1e-2


@pytest.mark.parametrize("reg_class", [regularizers.Regularizer_l21swl, regularizers.Regularizer_l21dwl])
def test_wavelet_l21_fista(reg_class):
    """Test that FISTA refuses the l21-norm wavelets, because it would group the coefficients along a spatial axis."""
    with pytest.raises(ValueError, match="l21-norm is not supported"):
        solvers.FISTA(regularizer=reg_class(0.1, "haar", 2))
