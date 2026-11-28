"""Qiskit statevector QAOA and the precomputed demo result."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.optimize import minimize

from app import markowitz
from app.universe import get_arrays

CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "qaoa_default.json"


class QAOASettings(TypedDict):
    n_select: int
    risk_aversion: float
    weighting: str
    selection: str
    depth: int
    shots: int
    seed: int
    starts: int
    maxiter: int


DEFAULT_SETTINGS: QAOASettings = {
    "n_select": 5,
    "risk_aversion": 1.0,
    "weighting": "markowitz",
    "selection": "exact",
    "depth": 2,
    "shots": 4096,
    "seed": 42,
    "starts": 3,
    "maxiter": 120,
}


class CacheUnavailableError(RuntimeError):
    """Raised when the precomputed QAOA result is missing or stale."""


def _fingerprint(
    tickers: list[str], mu: np.ndarray, cov: np.ndarray
) -> str:
    payload = {
        "tickers": tickers,
        "expected_returns": mu.tolist(),
        "covariance_matrix": cov.tolist(),
        "settings": DEFAULT_SETTINGS,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _cost_operator(
    mu: np.ndarray, cov: np.ndarray, k: int, risk_aversion: float, penalty: float
) -> SparsePauliOp:
    """Build the Ising operator for risk*x'cov*x - mu'x + penalty*(sum(x)-k)^2."""
    n = len(mu)
    quadratic = risk_aversion * cov + penalty * np.ones((n, n))
    linear = -mu - 2 * penalty * k

    def pauli(*indices: int) -> str:
        symbols = ["I"] * n
        for index in indices:
            symbols[index] = "Z"
        return "".join(reversed(symbols))

    terms: list[tuple[str, float]] = []
    offset = penalty * k**2
    for i in range(n):
        coefficient = linear[i] + quadratic[i, i]
        terms.append((pauli(i), float(-coefficient / 2)))
        offset += coefficient / 2
        for j in range(i + 1, n):
            weight = 2 * quadratic[i, j]
            terms.extend(
                [
                    (pauli(i, j), float(weight / 4)),
                    (pauli(i), float(-weight / 4)),
                    (pauli(j), float(-weight / 4)),
                ]
            )
            offset += weight / 4
    terms.append(("I" * n, float(offset)))
    return SparsePauliOp.from_list(terms).simplify()


def precompute_default(cache_path: Path = CACHE_PATH) -> dict[str, Any]:
    """Run Qiskit QAOA once and write the supported web-demo result."""
    tickers, mu, cov = get_arrays()
    n = len(tickers)
    k = DEFAULT_SETTINGS["n_select"]
    risk_aversion = DEFAULT_SETTINGS["risk_aversion"]
    depth = DEFAULT_SETTINGS["depth"]
    shots = DEFAULT_SETTINGS["shots"]

    bitstrings = np.arange(2**n)
    selections = ((bitstrings[:, None] >> np.arange(n)) & 1).astype(float)
    objectives = (
        risk_aversion * np.einsum("bi,ij,bj->b", selections, cov, selections)
        - selections @ mu
    )
    cardinalities = selections.sum(axis=1)
    feasible = cardinalities == k
    optimum_index = int(np.argmin(np.where(feasible, objectives, np.inf)))
    optimum_value = float(objectives[optimum_index])
    worst_value = float(np.max(objectives[feasible]))
    violations = cardinalities - k
    infeasible = ~feasible
    penalty_threshold = float(
        max(
            0.0,
            np.max(
                (optimum_value - objectives[infeasible])
                / violations[infeasible] ** 2
            ),
        )
    )
    penalty = 1.1 * penalty_threshold
    energies = objectives + penalty * violations**2

    ansatz = QAOAAnsatz(
        _cost_operator(mu, cov, k, risk_aversion, penalty), reps=depth
    )
    circuit_template = transpile(
        ansatz, basis_gates=["cx", "rx", "rz"], optimization_level=0
    )
    rng = np.random.default_rng(DEFAULT_SETTINGS["seed"])
    gamma_scale = np.pi / max(float(np.ptp(energies)), 1e-12)
    starts = [
        np.concatenate(
            [
                rng.uniform(0, 2 * gamma_scale, depth),
                rng.uniform(0, np.pi / 2, depth),
            ]
        )
        for _ in range(DEFAULT_SETTINGS["starts"])
    ]

    def probabilities(theta: np.ndarray) -> np.ndarray:
        # QAOAAnsatz orders its parameters as [beta..., gamma...].
        angles = np.concatenate([theta[depth:], theta[:depth]])
        circuit = circuit_template.copy()
        circuit.assign_parameters(angles.tolist(), inplace=True)
        return Statevector(circuit).probabilities()

    def expected_energy(theta: np.ndarray) -> float:
        return float(probabilities(theta) @ energies)

    candidates = [
        minimize(
            expected_energy,
            start,
            method="COBYLA",
            options={"maxiter": DEFAULT_SETTINGS["maxiter"]},
        )
        for start in starts
    ]
    best = min(candidates, key=lambda result: result.fun)
    probs = probabilities(np.asarray(best.x))
    counts = rng.multinomial(shots, probs)

    sampled_feasible = np.flatnonzero(feasible & (counts > 0))
    if sampled_feasible.size == 0:
        raise RuntimeError(
            f"QAOA produced no feasible portfolio in {shots} shots; "
            "increase shots or adjust the QAOA configuration."
        )
    selected_index = int(
        sampled_feasible[np.argmin(objectives[sampled_feasible])]
    )
    selected = np.flatnonzero(selections[selected_index]).tolist()
    valid_shots = int(counts[feasible].sum())
    optimal_shots = int(counts[optimum_index])
    feasible_ratios = (
        (worst_value - objectives[feasible]) / (worst_value - optimum_value)
        if worst_value != optimum_value
        else np.ones(int(feasible.sum()))
    )
    approximation_ratio = float(counts[feasible] @ feasible_ratios / valid_shots)

    selected_array = np.asarray(selected, dtype=np.int64)
    selected_mu = mu[selected_array]
    selected_cov = cov[np.ix_(selected_array, selected_array)]
    weights = markowitz.solve_weights(
        selected_mu, selected_cov, risk_aversion
    )
    stats = markowitz.portfolio_stats(
        selected_mu, selected_cov, weights, risk_aversion
    )
    response = {
        "algorithm": "qaoa",
        "tickers": [tickers[index] for index in selected],
        "weights": {
            tickers[index]: round(float(weight), 6)
            for index, weight in zip(selected, weights, strict=True)
        },
        **{key: round(value, 6) for key, value in stats.items()},
        "n_select": k,
        "selection": "qaoa",
        "weighting": DEFAULT_SETTINGS["weighting"],
        "risk_aversion": risk_aversion,
        "depth": depth,
        "shots": shots,
        "valid_fraction": valid_shots / shots,
        "approximation_ratio": round(float(approximation_ratio), 6),
        "probability_optimal": optimal_shots / shots,
    }
    cache = {
        "fingerprint": _fingerprint(tickers, mu, cov),
        "settings": DEFAULT_SETTINGS,
        "result": response,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2) + "\n")
    return cache


def load_default_cache() -> dict[str, Any]:
    """Return the demo result only if it matches the current stock universe."""
    if not CACHE_PATH.is_file():
        raise CacheUnavailableError(
            "QAOA cache is missing; run `uv run python -m app.qaoa` in backend."
        )
    try:
        cache = json.loads(CACHE_PATH.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheUnavailableError(f"Unable to read QAOA cache: {exc}") from exc

    tickers, mu, cov = get_arrays()
    if cache.get("fingerprint") != _fingerprint(tickers, mu, cov):
        raise CacheUnavailableError(
            "QAOA cache does not match data/stocks.json; "
            "regenerate it with `uv run python -m app.qaoa` in backend."
        )
    return cache["result"]


if __name__ == "__main__":
    result = precompute_default()
    print(f"Wrote {CACHE_PATH}")
    print(f"QAOA selected: {', '.join(result['result']['tickers'])}")

