"""Mean-variance (Markowitz) portfolio selection.

Two-stage procedure:
  1. Selection — which k assets to hold
     - "topk":   solve the continuous problem, keep the k largest weights
     - "exact":  search every k-subset, keep the one with best utility
  2. Weighting — how to weight the chosen assets
     - "equal":     equal weights
     - "markowitz": re-solve the QP restricted to the chosen subset

The QP is:  maximize   w'μ − λ w'Σw
            subject to sum(w) = 1,  w ≥ 0
which is equivalent to minimizing λ w'Σw − w'μ.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

Weighting = Literal["equal", "markowitz"]
Selection = Literal["topk", "exact"]


class OptimizationError(RuntimeError):
    """Raised when the optimizer fails to find a feasible solution."""


def solve_weights(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    risk_aversion: float,
) -> NDArray[np.float64]:
    """Solve the long-only mean-variance problem on a universe of assets."""
    n = int(mu.shape[0])
    if n == 1:
        return np.array([1.0], dtype=np.float64)
    if n == 0:
        raise OptimizationError("empty universe")
    if risk_aversion <= 0:
        raise OptimizationError("risk_aversion must be positive")

    lam = float(risk_aversion)

    def objective(w: NDArray[np.float64]) -> float:
        return float(lam * (w @ cov @ w) - mu @ w)

    def gradient(w: NDArray[np.float64]) -> NDArray[np.float64]:
        return 2.0 * lam * (cov @ w) - mu

    w0 = np.full(n, 1.0 / n, dtype=np.float64)
    result = minimize(
        objective,
        w0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: float(np.sum(w) - 1.0),
                "jac": lambda w: np.ones_like(w),
            }
        ],
    )
    if not result.success:
        raise OptimizationError(f"mean-variance QP failed: {result.message}")

    w = np.clip(np.asarray(result.x, dtype=np.float64), 0.0, 1.0)
    total = float(w.sum())
    if total <= 1e-12:
        raise OptimizationError("degenerate all-zero solution")
    return w / total


def portfolio_stats(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    weights: NDArray[np.float64],
    risk_aversion: float,
) -> dict[str, float]:
    ret = float(weights @ mu)
    variance = float(weights @ cov @ weights)
    risk = float(np.sqrt(max(variance, 0.0)))
    sharpe = ret / risk if risk > 1e-12 else 0.0
    return {
        "expected_return": ret,
        "risk": risk,
        "sharpe": sharpe,
        "utility": ret - risk_aversion * variance,
    }


def _finalize(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    indices: NDArray[np.int64],
    risk_aversion: float,
    weighting: Weighting,
) -> dict[str, Any]:
    k = int(indices.shape[0])
    sub_cov = cov[np.ix_(indices, indices)]
    sub_mu = mu[indices]

    if weighting == "equal":
        w_sub = np.full(k, 1.0 / k, dtype=np.float64)
    else:
        w_sub = solve_weights(sub_mu, sub_cov, risk_aversion)

    stats = portfolio_stats(sub_mu, sub_cov, w_sub, risk_aversion)
    return {
        "indices": indices.tolist(),
        "weights": w_sub.tolist(),
        **stats,
    }


def select_topk(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    k: int,
    risk_aversion: float,
    weighting: Weighting,
) -> dict[str, Any]:
    w_full = solve_weights(mu, cov, risk_aversion)
    indices = np.argsort(-w_full)[:k].astype(np.int64)
    result = _finalize(mu, cov, indices, risk_aversion, weighting)
    result["full_weights"] = w_full.tolist()
    return result


def select_exact(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    k: int,
    risk_aversion: float,
    weighting: Weighting,
) -> dict[str, Any]:
    n = int(mu.shape[0])
    best_indices: NDArray[np.int64] | None = None
    best_utility = -np.inf

    for subset in combinations(range(n), k):
        indices = np.asarray(subset, dtype=np.int64)
        try:
            candidate = _finalize(mu, cov, indices, risk_aversion, "markowitz")
        except OptimizationError:
            continue
        if candidate["utility"] > best_utility:
            best_utility = candidate["utility"]
            best_indices = indices

    if best_indices is None:
        raise OptimizationError("no feasible subset found")
    return _finalize(mu, cov, best_indices, risk_aversion, weighting)


def optimize(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    k: int,
    risk_aversion: float = 1.0,
    weighting: Weighting = "markowitz",
    selection: Selection = "exact",
) -> dict[str, Any]:
    """Select k assets and weight them. Returns indices + weights + stats."""
    n = int(mu.shape[0])
    if not 1 <= k <= n:
        raise OptimizationError(f"k must be in [1, {n}], got {k}")
    if cov.shape != (n, n):
        raise OptimizationError("covariance shape mismatch")
    if risk_aversion <= 0:
        raise OptimizationError("risk_aversion must be positive")

    if selection == "exact":
        return select_exact(mu, cov, k, risk_aversion, weighting)
    return select_topk(mu, cov, k, risk_aversion, weighting)
