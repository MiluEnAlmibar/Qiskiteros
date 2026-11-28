"""Feasible-subspace QAOA for improving an existing equal-weight basket."""

from __future__ import annotations

from itertools import combinations
from math import asin, pi, sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from app import markowitz

DEPTH = 1
SHOTS = 1024
OPTIMIZER_SHOTS = 128
MAX_ITERATIONS = 24
STATEVECTOR_MAX_QUBITS = 12
MPS_MAX_BOND_DIMENSION = 64


class AdvisorError(RuntimeError):
    """Raised when a feasible QAOA recommendation cannot be produced."""


def _prepare_w_state(circuit: QuantumCircuit, qubits: list[int]) -> None:
    """Prepare a uniform one-excitation state using partial XY exchanges."""
    if not qubits:
        raise ValueError("A W state requires at least one qubit")
    if len(qubits) == 1:
        circuit.x(qubits[0])
        return

    circuit.x(qubits[0])
    for index, target in enumerate(qubits[1:], start=1):
        theta = asin(1.0 / sqrt(len(qubits) - index + 1))
        circuit.rxx(theta, qubits[0], target)
        circuit.ryy(theta, qubits[0], target)
        circuit.s(target)


def _pauli(n: int, *indices: int, symbol: str = "Z") -> str:
    symbols = ["I"] * n
    for index in indices:
        symbols[index] = symbol
    return "".join(reversed(symbols))


def _swap_cost_operator(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    held_indices: list[int],
    risk_aversion: float,
) -> SparsePauliOp:
    """Encode equal-weight utility after one sell/buy swap as a diagonal QUBO."""
    n = len(mu)
    held = np.zeros(n, dtype=np.float64)
    held[held_indices] = 1.0
    action_sign = np.where(held > 0.5, -1.0, 1.0)
    risk_scale = risk_aversion / len(held_indices)

    constant = float(risk_scale * (held @ cov @ held) - held @ mu)
    linear = (
        2.0 * risk_scale * action_sign * (cov @ held)
        - action_sign * mu
        + risk_scale * np.diag(cov)
    )
    pair = 2.0 * risk_scale * (
        action_sign[:, None] * cov * action_sign[None, :]
    )
    pair = np.triu(pair, k=1)

    z_coefficients = -linear / 2.0
    identity = constant + float(linear.sum()) / 2.0
    identity += float(pair.sum()) / 4.0
    for i in range(n):
        z_coefficients[i] -= float(pair[i].sum() + pair[:, i].sum()) / 4.0

    terms: list[tuple[str, float]] = [("I" * n, identity)]
    terms.extend(
        (_pauli(n, i), float(coefficient))
        for i, coefficient in enumerate(z_coefficients)
        if abs(float(coefficient)) > 1e-15
    )
    terms.extend(
        (_pauli(n, i, j), float(pair[i, j] / 4.0))
        for i in range(n)
        for j in range(i + 1, n)
        if abs(float(pair[i, j])) > 1e-15
    )
    return SparsePauliOp.from_list(terms).simplify()


def _swap_mixer(
    n: int, held_indices: list[int], unheld_indices: list[int]
) -> SparsePauliOp:
    """Build XY mixers that preserve one sell and one buy excitation."""
    terms: list[tuple[str, float]] = []
    for group in (held_indices, unheld_indices):
        for first, second in combinations(group, 2):
            terms.extend(
                [
                    (_pauli(n, first, second, symbol="X"), 0.5),
                    (_pauli(n, first, second, symbol="Y"), 0.5),
                ]
            )
    return SparsePauliOp.from_list(terms).simplify()


def _portfolio_energy(
    indices: list[int],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    risk_aversion: float,
) -> float:
    selected = np.zeros(len(mu), dtype=np.float64)
    selected[indices] = 1.0
    return float(
        risk_aversion / len(indices) * (selected @ cov @ selected)
        - selected @ mu
    )


def _portfolio_metrics(
    indices: list[int],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    risk_aversion: float,
) -> dict[str, float]:
    selected = np.asarray(indices, dtype=np.int64)
    weights = np.full(len(indices), 1.0 / len(indices), dtype=np.float64)
    return markowitz.portfolio_stats(
        mu[selected], cov[np.ix_(selected, selected)], weights, risk_aversion
    )


def _rounded_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 6) for key, value in metrics.items()}


def _validate_holdings(
    tickers: list[str], holdings: list[str], max_swaps: int
) -> list[int]:
    if not holdings:
        raise ValueError("holdings must contain at least one ticker")
    if len(set(holdings)) != len(holdings):
        raise ValueError("holdings cannot contain duplicate tickers")
    if max_swaps not in (1, 2, 3):
        raise ValueError("max_swaps must be 1, 2, or 3")
    unknown = sorted(set(holdings) - set(tickers))
    if unknown:
        raise ValueError(f"holdings are not in the selected dataset: {unknown}")
    return sorted(tickers.index(ticker) for ticker in holdings)


def _swap_candidates(
    current: list[int],
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    risk_aversion: float,
) -> list[dict[str, Any]]:
    held_set = set(current)
    unheld = [index for index in range(len(tickers)) if index not in held_set]
    candidates: list[dict[str, Any]] = []
    for sell in current:
        for buy in unheld:
            indices = sorted((held_set - {sell}) | {buy})
            metrics = _portfolio_metrics(indices, mu, cov, risk_aversion)
            candidates.append(
                {
                    "sell": sell,
                    "buy": buy,
                    "indices": indices,
                    "mask": (1 << sell) | (1 << buy),
                    "metrics": metrics,
                    "energy": _portfolio_energy(
                        indices, mu, cov, risk_aversion
                    ),
                }
            )
    return candidates


def _plan_result(
    algorithm: str,
    tickers: list[str],
    initial_indices: list[int],
    current_indices: list[int],
    swaps: list[dict[str, Any]],
    baseline_metrics: dict[str, float],
    current_metrics: dict[str, float],
    max_swaps: int,
) -> dict[str, Any]:
    return {
        "algorithm": algorithm,
        "current_tickers": [tickers[index] for index in initial_indices],
        "recommended_tickers": [tickers[index] for index in current_indices],
        "swaps": swaps,
        "before": _rounded_metrics(baseline_metrics),
        "after": _rounded_metrics(current_metrics),
        "n_holdings": len(current_indices),
        "weighting": "equal",
        "max_swaps": max_swaps,
    }


def _run_qaoa_round(
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    held_indices: list[int],
    candidates: list[dict[str, Any]],
    risk_aversion: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    n = len(mu)
    held_set = set(held_indices)
    unheld_indices = [index for index in range(n) if index not in held_set]
    initial_state = QuantumCircuit(n)
    _prepare_w_state(initial_state, held_indices)
    _prepare_w_state(initial_state, unheld_indices)
    cost_operator = _swap_cost_operator(mu, cov, held_indices, risk_aversion)
    mixer_operator = _swap_mixer(n, held_indices, unheld_indices)
    ansatz = QAOAAnsatz(
        cost_operator,
        reps=DEPTH,
        initial_state=initial_state,
        mixer_operator=mixer_operator,
    )

    candidate_energies = np.asarray(
        [candidate["energy"] for candidate in candidates], dtype=np.float64
    )
    energy_range = float(np.ptp(candidate_energies))
    gamma_scale = pi / max(energy_range, 1e-8)
    rng = np.random.default_rng(seed)
    initial_parameters = np.asarray(
        [rng.uniform(0.0, 2.0 * gamma_scale), rng.uniform(0.0, pi / 2.0)]
    )
    exact_statevector = n <= STATEVECTOR_MAX_QUBITS
    simulator: AerSimulator | None = None
    circuit_template: QuantumCircuit
    if exact_statevector:
        transpiled = transpile(
            ansatz, basis_gates=["cx", "rx", "rz"], optimization_level=0
        )
        if not isinstance(transpiled, QuantumCircuit):
            raise RuntimeError("Qiskit did not return a transpiled circuit")
        circuit_template = transpiled
    else:
        simulator = AerSimulator(
            method="matrix_product_state",
            matrix_product_state_max_bond_dimension=MPS_MAX_BOND_DIMENSION,
            matrix_product_state_truncation_threshold=1e-6,
        )
        transpiled = transpile(ansatz, simulator, optimization_level=0)
        if not isinstance(transpiled, QuantumCircuit):
            raise RuntimeError("Qiskit did not return a transpiled circuit")
        circuit_template = transpiled
        circuit_template.measure_all()

    simulator_runs = 0

    def parameter_values(theta: NDArray[np.float64]) -> list[float]:
        # QAOAAnsatz orders its parameters as [beta, gamma].
        return [float(theta[1]), float(theta[0])]

    def parameterized_circuit(theta: NDArray[np.float64]) -> QuantumCircuit:
        circuit = circuit_template.copy()
        circuit.assign_parameters(parameter_values(theta), inplace=True)
        return circuit

    def sample_counts(
        theta: NDArray[np.float64], shots: int
    ) -> dict[int, int]:
        nonlocal simulator_runs
        if simulator is None:
            raise RuntimeError("The sampled simulator is not initialized")
        circuit = parameterized_circuit(theta)
        result = simulator.run(
            circuit, shots=shots, seed_simulator=seed + simulator_runs
        ).result()
        simulator_runs += 1
        return {
            int(bitstring.replace(" ", ""), 2): count
            for bitstring, count in result.get_counts().items()
        }

    def expected_energy(theta: NDArray[np.float64]) -> float:
        if exact_statevector:
            circuit = parameterized_circuit(theta)
            energy = Statevector(circuit).expectation_value(cost_operator)
            return float(complex(energy).real)

        counts = sample_counts(theta, OPTIMIZER_SHOTS)
        total = sum(counts.values())
        energy = 0.0
        held = np.zeros(n, dtype=np.float64)
        held[held_indices] = 1.0
        signs = np.where(held > 0.5, -1.0, 1.0)
        for mask, count in counts.items():
            actions = np.fromiter(
                ((mask >> index) & 1 for index in range(n)),
                dtype=np.float64,
                count=n,
            )
            selection = held + actions * signs
            candidate_energy = (
                risk_aversion
                / len(held_indices)
                * (selection @ cov @ selection)
                - selection @ mu
            )
            energy += count * float(candidate_energy)
        return float(energy / total)

    optimized = minimize(
        expected_energy,
        initial_parameters,
        method="COBYLA",
        options={"maxiter": MAX_ITERATIONS},
    )
    if not optimized.success and not np.isfinite(optimized.fun):
        raise AdvisorError(f"QAOA parameter optimization failed: {optimized.message}")

    if exact_statevector:
        circuit = parameterized_circuit(np.asarray(optimized.x))
        probabilities = Statevector(circuit).probabilities()
        sampled_counts = {
            index: int(count)
            for index, count in enumerate(rng.multinomial(SHOTS, probabilities))
            if count > 0
        }
    else:
        sampled_counts = sample_counts(np.asarray(optimized.x), SHOTS)

    by_mask = {candidate["mask"]: candidate for candidate in candidates}
    feasible_counts = {
        mask: count
        for mask, count in sampled_counts.items()
        if mask in by_mask
    }
    valid_shots = sum(feasible_counts.values())
    if valid_shots == 0:
        raise AdvisorError(
            "QAOA produced no valid one-swap samples; try again or use fewer "
            "concurrent requests."
        )

    selected = min(
        (by_mask[mask] for mask in feasible_counts),
        key=lambda candidate: (candidate["energy"], candidate["mask"]),
    )
    best_energy = min(candidate["energy"] for candidate in candidates)
    worst_energy = max(candidate["energy"] for candidate in candidates)
    quality = (
        1.0
        if np.isclose(best_energy, worst_energy)
        else (worst_energy - selected["energy"]) / (worst_energy - best_energy)
    )
    diagnostics = {
        "depth": DEPTH,
        "shots": SHOTS,
        "valid_fraction": valid_shots / SHOTS,
        "local_optimum_ratio": float(np.clip(quality, 0.0, 1.0)),
    }
    return selected, diagnostics


def recommend(
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float = 1.0,
) -> dict[str, Any]:
    """Greedily apply up to three improving QAOA-selected one-for-one swaps."""
    initial_indices = _validate_holdings(tickers, holdings, max_swaps)
    current = initial_indices.copy()
    current_metrics = _portfolio_metrics(current, mu, cov, risk_aversion)
    baseline_metrics = dict(current_metrics)
    swaps: list[dict[str, Any]] = []

    for step in range(max_swaps):
        candidates = _swap_candidates(
            current, tickers, mu, cov, risk_aversion
        )
        if not candidates:
            break

        if len(candidates) == 1 or np.ptp(
            [candidate["energy"] for candidate in candidates]
        ) <= 1e-12:
            selected = min(
                candidates, key=lambda candidate: (candidate["energy"], candidate["mask"])
            )
            diagnostics = {
                "depth": 0,
                "shots": 1,
                "valid_fraction": 1.0,
                "local_optimum_ratio": 1.0,
            }
        else:
            selected, diagnostics = _run_qaoa_round(
                mu,
                cov,
                current,
                candidates,
                risk_aversion,
                seed=42 + step,
            )

        utility_before = current_metrics["utility"]
        utility_after = selected["metrics"]["utility"]
        if utility_after <= utility_before + 1e-12:
            break

        swaps.append(
            {
                "sell_ticker": tickers[selected["sell"]],
                "buy_ticker": tickers[selected["buy"]],
                "utility_before": round(utility_before, 6),
                "utility_after": round(utility_after, 6),
                **{
                    key: round(value, 6)
                    for key, value in diagnostics.items()
                    if key == "local_optimum_ratio"
                },
                "depth": diagnostics["depth"],
                "shots": diagnostics["shots"],
                "valid_fraction": round(diagnostics["valid_fraction"], 6),
            }
        )
        current = selected["indices"]
        current_metrics = selected["metrics"]

    return _plan_result(
        "qaoa_feasible_swap",
        tickers,
        initial_indices,
        current,
        swaps,
        baseline_metrics,
        current_metrics,
        max_swaps,
    )


def recommend_classical(
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float = 1.0,
) -> dict[str, Any]:
    """Exhaustively choose the best improving one-for-one swap at each step."""
    initial_indices = _validate_holdings(tickers, holdings, max_swaps)
    current = initial_indices.copy()
    current_metrics = _portfolio_metrics(current, mu, cov, risk_aversion)
    baseline_metrics = dict(current_metrics)
    swaps: list[dict[str, Any]] = []

    for _ in range(max_swaps):
        candidates = _swap_candidates(
            current, tickers, mu, cov, risk_aversion
        )
        if not candidates:
            break
        selected = min(
            candidates,
            key=lambda candidate: (candidate["energy"], candidate["mask"]),
        )
        utility_before = current_metrics["utility"]
        utility_after = selected["metrics"]["utility"]
        if utility_after <= utility_before + 1e-12:
            break

        swaps.append(
            {
                "sell_ticker": tickers[selected["sell"]],
                "buy_ticker": tickers[selected["buy"]],
                "utility_before": round(utility_before, 6),
                "utility_after": round(utility_after, 6),
            }
        )
        current = selected["indices"]
        current_metrics = selected["metrics"]

    return _plan_result(
        "classical_exact_swap_search",
        tickers,
        initial_indices,
        current,
        swaps,
        baseline_metrics,
        current_metrics,
        max_swaps,
    )
