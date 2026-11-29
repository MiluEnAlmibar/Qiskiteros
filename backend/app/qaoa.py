"""Qiskit QAOA optimization and cached demo results."""

from __future__ import annotations

import hashlib
import json
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from app import markowitz
from app.universe import get_arrays

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_PATH = DATA_DIR / "qaoa_default.json"
CACHE_PATHS = {
    "synthetic": CACHE_PATH,
    "msci_top10": DATA_DIR / "qaoa_msci_top10.json",
    "msci_top25": DATA_DIR / "qaoa_msci_top25.json",
}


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
    "weighting": "equal",
    "selection": "exact",
    "depth": 2,
    "shots": 4096,
    "seed": 42,
    "starts": 3,
    "maxiter": 120,
}
TOP25_SETTINGS: QAOASettings = {
    **DEFAULT_SETTINGS,
    "depth": 1,
    "starts": 1,
    "maxiter": 48,
}
SETTINGS_BY_DATASET = {
    "synthetic": DEFAULT_SETTINGS,
    "msci_top10": DEFAULT_SETTINGS,
    "msci_top25": TOP25_SETTINGS,
}
STATEVECTOR_MAX_QUBITS = 12
MPS_MAX_BOND_DIMENSION = 64
MPS_OPTIMIZER_SHOTS = 128
QAOA_FORMULATION_VERSION = 2


class CacheUnavailableError(RuntimeError):
    """Raised when the precomputed QAOA result is missing or stale."""


def _fingerprint(
    tickers: list[str],
    mu: np.ndarray,
    cov: np.ndarray,
    settings: QAOASettings,
    dataset_id: str,
) -> str:
    payload = {
        "tickers": tickers,
        "expected_returns": mu.tolist(),
        "covariance_matrix": cov.tolist(),
        "settings": settings,
        "formulation_version": QAOA_FORMULATION_VERSION,
    }
    if dataset_id == "msci_top25":
        payload["simulator"] = {
            "method": "matrix_product_state",
            "max_bond_dimension": MPS_MAX_BOND_DIMENSION,
            "optimizer_shots": MPS_OPTIMIZER_SHOTS,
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


def precompute_default(
    cache_path: Path | None = None,
    dataset_id: str = "synthetic",
    settings_override: QAOASettings | None = None,
) -> dict[str, Any]:
    """Run Qiskit QAOA once and write a dataset/settings result."""
    tickers, mu, cov = get_arrays(dataset_id)
    output_path = cache_path or CACHE_PATHS[dataset_id]
    settings = settings_override or SETTINGS_BY_DATASET[dataset_id]
    n = len(tickers)
    k = settings["n_select"]
    risk_aversion = settings["risk_aversion"]
    depth = settings["depth"]
    shots = settings["shots"]

    def objective(selection: np.ndarray) -> float:
        return float(
            risk_aversion / k * (selection @ cov @ selection) - selection @ mu
        )

    if n <= STATEVECTOR_MAX_QUBITS:
        bitstrings = np.arange(2**n)
        selections = ((bitstrings[:, None] >> np.arange(n)) & 1).astype(float)
        objectives = (
            risk_aversion
            / k
            * np.einsum("bi,ij,bj->b", selections, cov, selections)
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
        optimum_mask = optimum_index
        simulation_method = "statevector"
    else:
        feasible_selections = np.zeros((comb(n, k), n), dtype=np.float64)
        for row, indices in enumerate(combinations(range(n), k)):
            feasible_selections[row, list(indices)] = 1.0
        feasible_objectives = (
            risk_aversion
            / k
            * np.einsum(
                "bi,ij,bj->b", feasible_selections, cov, feasible_selections
            )
            - feasible_selections @ mu
        )
        optimum_row = int(np.argmin(feasible_objectives))
        optimum_value = float(feasible_objectives[optimum_row])
        worst_value = float(np.max(feasible_objectives))
        optimum_selection = feasible_selections[optimum_row]
        optimum_mask = sum(
            (1 << index)
            for index in np.flatnonzero(optimum_selection).tolist()
        )
        objective_bound = float(
            risk_aversion / k * np.abs(cov).sum() + np.abs(mu).sum()
        )
        penalty = objective_bound + 1e-6
        energy_range = objective_bound + penalty * max(k, n - k) ** 2
        energies = np.asarray([0.0, energy_range], dtype=np.float64)
        simulation_method = "matrix_product_state"

    ansatz = QAOAAnsatz(
        _cost_operator(mu, cov, k, risk_aversion / k, penalty), reps=depth
    )
    simulator: AerSimulator | None = None
    if simulation_method == "statevector":
        circuit_template = transpile(
            ansatz, basis_gates=["cx", "rx", "rz"], optimization_level=0
        )
    else:
        simulator = AerSimulator(
            method="matrix_product_state",
            matrix_product_state_max_bond_dimension=MPS_MAX_BOND_DIMENSION,
            matrix_product_state_truncation_threshold=1e-6,
        )
        circuit_template = transpile(ansatz, simulator, optimization_level=0)
        circuit_template.measure_all()
    rng = np.random.default_rng(settings["seed"])
    gamma_scale = np.pi / max(float(np.ptp(energies)), 1e-12)
    starts = [
        np.concatenate(
            [
                rng.uniform(0, 2 * gamma_scale, depth),
                rng.uniform(0, np.pi / 2, depth),
            ]
        )
        for _ in range(settings["starts"])
    ]

    simulator_runs = 0

    def sample_counts(theta: np.ndarray, sample_shots: int) -> dict[str, int]:
        nonlocal simulator_runs
        if simulator is None:
            raise RuntimeError("Qiskit Aer is required for large-universe QAOA.")
        angles = np.concatenate([theta[depth:], theta[:depth]])
        circuit = circuit_template.assign_parameters(angles.tolist(), inplace=False)
        result = simulator.run(
            circuit,
            shots=sample_shots,
            seed_simulator=settings["seed"] + simulator_runs,
        ).result()
        simulator_runs += 1
        return result.get_counts()

    def expected_energy(theta: np.ndarray) -> float:
        if simulation_method == "statevector":
            # QAOAAnsatz orders its parameters as [beta..., gamma...].
            angles = np.concatenate([theta[depth:], theta[:depth]])
            circuit = circuit_template.copy()
            circuit.assign_parameters(angles.tolist(), inplace=True)
            return float(Statevector(circuit).probabilities() @ energies)

        counts = sample_counts(theta, MPS_OPTIMIZER_SHOTS)
        total_energy = 0.0
        total_count = 0
        for bitstring, count in counts.items():
            mask = int(bitstring.replace(" ", ""), 2)
            selection = np.fromiter(
                ((mask >> index) & 1 for index in range(n)),
                dtype=np.float64,
                count=n,
            )
            total_energy += count * (
                objective(selection)
                + penalty * (float(selection.sum()) - k) ** 2
            )
            total_count += count
        return total_energy / total_count

    candidates = [
        minimize(
            expected_energy,
            start,
            method="COBYLA",
            options={"maxiter": settings["maxiter"]},
        )
        for start in starts
    ]
    best = min(candidates, key=lambda result: result.fun)
    if simulation_method == "statevector":
        angles = np.concatenate([best.x[depth:], best.x[:depth]])
        circuit = circuit_template.copy()
        circuit.assign_parameters(angles.tolist(), inplace=True)
        probabilities = Statevector(circuit).probabilities()
        sampled_counts = {
            index: int(count)
            for index, count in enumerate(rng.multinomial(shots, probabilities))
            if count > 0
        }
    else:
        sampled_counts = {
            int(bitstring.replace(" ", ""), 2): count
            for bitstring, count in sample_counts(np.asarray(best.x), shots).items()
        }

    feasible_samples: list[tuple[int, int, float]] = []
    for mask, count in sampled_counts.items():
        selection = np.fromiter(
            ((mask >> index) & 1 for index in range(n)),
            dtype=np.float64,
            count=n,
        )
        if selection.sum() == k:
            feasible_samples.append((mask, count, objective(selection)))
    valid_shots = sum(count for _, count, _ in feasible_samples)
    if valid_shots == 0:
        raise RuntimeError(
            f"QAOA produced no feasible portfolio in {shots} shots; "
            "increase shots or adjust the QAOA configuration."
        )
    selected_mask = min(feasible_samples, key=lambda sample: sample[2])[0]
    selected = [index for index in range(n) if (selected_mask >> index) & 1]
    optimal_shots = sampled_counts.get(optimum_mask, 0)
    approximation_ratio = (
        sum(
            count
            * (
                (worst_value - value) / (worst_value - optimum_value)
                if worst_value != optimum_value
                else 1.0
            )
            for _, count, value in feasible_samples
        )
        / valid_shots
    )

    selected_array = np.asarray(selected, dtype=np.int64)
    selected_mu = mu[selected_array]
    selected_cov = cov[np.ix_(selected_array, selected_array)]
    weights = np.full(k, 1.0 / k, dtype=np.float64)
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
        "weighting": settings["weighting"],
        "risk_aversion": risk_aversion,
        "depth": depth,
        "shots": shots,
        "valid_fraction": valid_shots / shots,
        "approximation_ratio": round(float(approximation_ratio), 6),
        "probability_optimal": optimal_shots / shots,
    }
    cache = {
        "dataset_id": dataset_id,
        "fingerprint": _fingerprint(tickers, mu, cov, settings, dataset_id),
        "settings": settings,
        "result": response,
    }
    if dataset_id == "msci_top25":
        cache["simulation_method"] = "Qiskit Aer matrix_product_state"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cache, indent=2) + "\n")
    return cache


def _cache_path_for_settings(
    dataset_id: str, settings: QAOASettings
) -> Path:
    if settings == SETTINGS_BY_DATASET[dataset_id]:
        return CACHE_PATHS[dataset_id]
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()[:20]
    return DATA_DIR / "qaoa_cache" / f"{dataset_id}_{fingerprint}.json"


def _load_cache(
    dataset_id: str, settings: QAOASettings, cache_path: Path
) -> dict[str, Any]:
    if not cache_path.is_file():
        raise CacheUnavailableError(
            f"QAOA cache at {str(cache_path)!r} is missing."
        )
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheUnavailableError(
            f"Unable to read QAOA cache for {dataset_id!r}: {exc}"
        ) from exc
    if not isinstance(cache, dict):
        raise CacheUnavailableError(
            f"QAOA cache for {dataset_id!r} has an invalid format."
        )

    tickers, mu, cov = get_arrays(dataset_id)
    cache_dataset_id = cache.get("dataset_id", "synthetic")
    if (
        cache_dataset_id != dataset_id
        or cache.get("fingerprint")
        != _fingerprint(tickers, mu, cov, settings, dataset_id)
    ):
        raise CacheUnavailableError(
            f"QAOA cache does not match dataset {dataset_id!r}; "
            "it will be recalculated."
        )
    result = cache.get("result")
    if not isinstance(result, dict):
        raise CacheUnavailableError(
            f"QAOA cache for {dataset_id!r} does not contain a result."
        )
    return result


def load_default_cache(dataset_id: str = "synthetic") -> dict[str, Any]:
    """Return a cached result only if it matches the selected stock universe."""
    return _load_cache(
        dataset_id,
        SETTINGS_BY_DATASET[dataset_id],
        CACHE_PATHS[dataset_id],
    )


def get_cached_or_compute(
    dataset_id: str, risk_aversion: float
) -> dict[str, Any]:
    """Reuse a matching QAOA result or compute and cache the requested settings."""
    settings: QAOASettings = {
        **SETTINGS_BY_DATASET[dataset_id],
        "risk_aversion": risk_aversion,
    }
    cache_path = _cache_path_for_settings(dataset_id, settings)
    try:
        return _load_cache(dataset_id, settings, cache_path)
    except CacheUnavailableError:
        cache = precompute_default(
            cache_path=cache_path,
            dataset_id=dataset_id,
            settings_override=settings,
        )
        return cache["result"]


if __name__ == "__main__":
    for dataset_id, cache_path in CACHE_PATHS.items():
        result = precompute_default(dataset_id=dataset_id)
        print(f"Wrote {cache_path}")
        print(f"QAOA selected: {', '.join(result['result']['tickers'])}")

