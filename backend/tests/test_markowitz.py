"""Tests for the Markowitz optimizer."""

from __future__ import annotations

import numpy as np
import pytest

from app.markowitz import OptimizationError, optimize, solve_weights
from app.universe import get_arrays


@pytest.fixture(scope="module")
def universe() -> tuple[list[str], np.ndarray, np.ndarray]:
    return get_arrays()


def test_solve_weights_simple() -> None:
    # Two identical assets -> equal weights
    mu = np.array([0.1, 0.1])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    w = solve_weights(mu, cov, risk_aversion=1.0)
    assert w.shape == (2,)
    assert np.isclose(w.sum(), 1.0)
    assert np.all(w >= 0.0)
    assert np.allclose(w, [0.5, 0.5], atol=1e-5)


def test_solve_weights_prefers_higher_return() -> None:
    mu = np.array([0.20, 0.05])
    cov = np.array([[0.04, 0.0], [0.0, 0.04]])
    w = solve_weights(mu, cov, risk_aversion=1.0)
    assert w[0] > w[1]


def test_exact_selection_respects_cardinality(
    universe: tuple[list[str], np.ndarray, np.ndarray],
) -> None:
    _, mu, cov = universe
    result = optimize(mu, cov, k=5, selection="exact", weighting="markowitz")
    assert len(result["indices"]) == 5
    assert len(result["weights"]) == 5
    assert np.isclose(sum(result["weights"]), 1.0)
    assert all(w >= 0.0 for w in result["weights"])
    assert 0.0 <= result["risk"] <= 1.0
    assert result["expected_return"] > 0.0


def test_exact_beats_or_ties_topk(
    universe: tuple[list[str], np.ndarray, np.ndarray],
) -> None:
    _, mu, cov = universe
    exact = optimize(mu, cov, k=5, selection="exact", weighting="markowitz")
    topk = optimize(mu, cov, k=5, selection="topk", weighting="markowitz")
    assert exact["utility"] >= topk["utility"] - 1e-9


def test_equal_weighting(universe: tuple[list[str], np.ndarray, np.ndarray]) -> None:
    _, mu, cov = universe
    result = optimize(mu, cov, k=4, selection="exact", weighting="equal")
    assert np.allclose(result["weights"], 0.25)


def test_exact_equal_weighting_selects_by_equal_weight_utility() -> None:
    mu = np.array([0.20, 0.12, 0.12])
    cov = np.diag([0.20, 0.02, 0.02])
    result = optimize(mu, cov, k=2, weighting="equal")
    assert result["indices"] == [1, 2]
    assert np.allclose(result["weights"], [0.5, 0.5])
    assert np.isclose(result["utility"], 0.11)


def test_invalid_k_raises(universe: tuple[list[str], np.ndarray, np.ndarray]) -> None:
    _, mu, cov = universe
    with pytest.raises(OptimizationError):
        optimize(mu, cov, k=0)
    with pytest.raises(OptimizationError):
        optimize(mu, cov, k=11)


def test_single_asset() -> None:
    mu = np.array([0.1])
    cov = np.array([[0.04]])
    result = optimize(mu, cov, k=1, selection="exact", weighting="equal")
    assert result["indices"] == [0]
    assert result["weights"] == [1.0]
