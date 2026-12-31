"""Tests for the data terms in `corrct.data_terms`."""

import numpy as np
import pytest

from corrct import data_terms, operators, regularizers, solvers

# Each data term is paired with the function that it is supposed to implement, where: r = x + background - data
ERROR = 0.3
WEIGHT = 0.7


def _huber(r: np.ndarray) -> np.ndarray:
    return np.where(np.abs(r) <= ERROR, r**2 / (2 * ERROR), np.abs(r) - ERROR / 2)


NORMS = {
    "l2": (data_terms.DataFidelity_l2, {}, lambda r: r**2 / 2),
    "l2w": (data_terms.DataFidelity_l2w, dict(weights=np.array([WEIGHT])), lambda r: WEIGHT * r**2 / 2),
    "l2b": (
        data_terms.DataFidelity_l2b,
        dict(local_error=ERROR),
        lambda r: np.fmax(np.abs(r) - np.sqrt(ERROR), 0) ** 2 / (2 * ERROR),
    ),
    "l1": (data_terms.DataFidelity_l1, {}, np.abs),
    "l1b": (data_terms.DataFidelity_l1b, dict(local_error=ERROR), lambda r: np.fmax(np.abs(r) - ERROR, 0)),
    "Huber": (data_terms.DataFidelity_Huber, dict(delta=ERROR), _huber),
}
DATA = 1.5


@pytest.mark.parametrize("background", [None, 0.4])
@pytest.mark.parametrize("sigma", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("name", [*NORMS, "KL"])
def test_proximals(name, sigma, background):
    """Test the proximals against the brute-force minimization of the functions they are derived from."""
    x_bg = 0.0 if background is None else background

    if name == "KL":
        norm = data_terms.DataFidelity_KL(background=background)

        def func(x):
            x_pos = np.fmax(x + x_bg, 1e-12)
            return np.where(x + x_bg > 0, x_pos - DATA * np.log(x_pos), np.inf)

    else:
        norm_class, kwargs, func_res = NORMS[name]
        norm = norm_class(**kwargs, background=background)

        def func(x):
            return func_res(x + x_bg - DATA)

    grid = np.linspace(-12, 12, 480001)
    func_grid = func(grid)

    points = np.array([-3.0, -0.5, 0.2, 0.9, 1.2, 1.5, 1.9, 2.5, 4.0])
    data = np.full_like(points, DATA)
    tau = 1 / sigma

    prox_x = np.array([grid[np.argmin((grid - v) ** 2 / 2 + tau * func_grid)] for v in points])

    norm.assign_data(data, sigma=sigma)
    try:
        result = points.copy()
        norm.apply_proximal_primal(result, tau)
        assert np.allclose(result, prox_x, atol=1e-3)
    except NotImplementedError:
        assert name == "Huber"

    # Moreau's identity gives the solution in the dual, starting from: dual + sigma * x_relax = sigma * points
    dual = np.zeros_like(points)
    norm.update_dual(dual, points)
    norm.apply_proximal_dual(dual)
    assert np.allclose(dual, sigma * (points - prox_x), atol=1e-3 * max(sigma, 1))


@pytest.mark.parametrize("name", NORMS)
def test_pdhg_solution(name):
    """Test that PDHG finds the minimum of the requested problem, when sigma is not 1."""
    norm_class, kwargs, func_res = NORMS[name]
    scale, weight = 4.0, 1.0

    grid = np.linspace(-1, 1, 200001)
    expected = grid[np.argmin(func_res(scale * grid - DATA) + weight * np.abs(grid))]

    A = operators.TransformDiagonalScaling((4,), np.float32(scale))
    solver = solvers.PDHG(data_term=norm_class(**kwargs), regularizer=regularizers.Regularizer_l1(weight))
    x, _ = solver(A, np.full(4, DATA, dtype=np.float32), 2000)
    assert np.allclose(x, expected, atol=1e-3)


@pytest.mark.parametrize("shape", [(24,), (4, 6), (2, 3, 4)])
def test_residual_norms(shape):
    """Test the norms of the residuals, for different numbers of dimensions."""
    residual = np.random.default_rng(0).standard_normal(shape)
    abs_res = np.abs(residual)

    assert data_terms.DataFidelity_l2().compute_residual_norm(residual) == pytest.approx(np.sum(residual**2))
    assert data_terms.DataFidelity_l1().compute_residual_norm(residual) == pytest.approx(np.sum(abs_res))
    l1b_norm = data_terms.DataFidelity_l1b(ERROR).compute_residual_norm(residual)
    assert l1b_norm == pytest.approx(np.sum(np.fmax(abs_res - ERROR, 0)))
    l21_norm = data_terms.DataFidelity_l21().compute_residual_norm(residual)
    assert l21_norm == pytest.approx(np.sum(np.sqrt(np.sum(residual**2, axis=0))))

    for delta in (ERROR, np.full(shape, ERROR)):
        huber_norm = data_terms.DataFidelity_Huber(delta).compute_residual_norm(residual)
        assert huber_norm == pytest.approx(np.sum(_huber(residual)))
    huber_norm = data_terms.DataFidelity_Huber(ERROR, l2_axis=0).compute_residual_norm(residual)
    assert huber_norm == pytest.approx(np.sum(_huber(np.sqrt(np.sum(residual**2, axis=0)))))
    assert data_terms.DataFidelity_Huber(0.0).compute_residual_norm(residual) == pytest.approx(np.sum(abs_res))


@pytest.mark.parametrize("sigma", [0.01, 1.0])
def test_l2b_residual(sigma):
    """Test that the dead-zone of the residual does not depend on sigma."""
    norm = data_terms.DataFidelity_l2b(0.25)
    norm.assign_data(np.zeros(4), sigma=sigma)
    assert np.allclose(norm.compute_residual(np.array([-1.0, -0.4, 0.4, 2.0])), [0.5, 0, 0, -1.5])


@pytest.mark.parametrize("norm", [data_terms.DataFidelity_l1(), data_terms.DataFidelity_Huber(ERROR)])
def test_null_weights(norm):
    """Test that null weights result in null duals, instead of NaNs."""
    dual = np.array([[0.0, 1.0, -5.0], [0.0, 0.1, -5.0]])
    norm.assign_data(None, sigma=1.0)
    norm.apply_proximal_dual(dual, np.array([[0.0], [0.5]]))
    assert np.all(dual[0] == 0)
    assert np.all(np.isfinite(dual)) and dual[1, 2] == -0.5


@pytest.mark.parametrize("data", [None, 0.4])
@pytest.mark.parametrize("l2_axis", [0, 1])
@pytest.mark.parametrize("group_weights", [False, True])
def test_l21_proximals(group_weights, l2_axis, data):
    """Test the optimality of the l21 primal proximal, and the relation with its dual."""
    points = np.random.default_rng(0).standard_normal((5, 6, 40)) * 2
    data = None if data is None else np.full_like(points, data)
    bias = 0 if data is None else data

    weight = 0.8 * np.ones((1, 1, 1))
    if group_weights:
        weight = np.expand_dims(np.linspace(0, 2, points.shape[l2_axis]), axis=tuple({0, 1, 2} - {l2_axis}))

    norm = data_terms.DataFidelity_l21(l2_axis=l2_axis)
    norm.assign_data(data, sigma=1.0)

    def objective(x):
        reg_val = np.linalg.norm(weight * (x - bias), axis=l2_axis, keepdims=True)
        return np.sum((x - points) ** 2 / 2, axis=l2_axis, keepdims=True) + reg_val

    primal = points.copy()
    norm.apply_proximal_primal(primal, weight)
    rng = np.random.default_rng(1)
    for scale in (1e-3, 1e-1, 1):
        assert np.all(objective(primal) <= objective(primal + scale * rng.standard_normal(points.shape)) + 1e-9)
    assert np.all(objective(primal) <= objective(points * 0 + bias) + 1e-9)

    dual = points.copy()
    norm.apply_proximal_dual(dual, weight)
    assert np.allclose(dual, points - primal, atol=1e-6)


def test_l21w_proximals():
    """Test that the weighted l21-norm is the same as using different weights with the l21-norm."""
    points = np.random.default_rng(0).standard_normal((3, 50)) * 2
    axis_weights = np.array([0.5, 1.0, 1.5])
    norm_w, norm = data_terms.DataFidelity_l21w(axis_weights), data_terms.DataFidelity_l21()
    weight = 0.7 * np.sqrt(axis_weights)[:, None]

    for method in ("apply_proximal_primal", "apply_proximal_dual"):
        result, expected = points.copy(), points.copy()
        getattr(norm_w, method)(result, 0.7)
        getattr(norm, method)(expected, weight)
        assert np.allclose(result, expected)
