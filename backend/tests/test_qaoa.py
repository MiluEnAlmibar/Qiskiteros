"""Tests for the Qiskit QAOA cost Hamiltonian."""

from __future__ import annotations

import json
from itertools import product

import numpy as np
from qiskit.quantum_info import Statevector

from app import qaoa
from app.qaoa import _cost_operator


def test_cost_operator_matches_portfolio_objective() -> None:
    mu = np.array([0.08, 0.12, 0.05])
    cov = np.array(
        [
            [0.04, 0.01, 0.0],
            [0.01, 0.09, 0.02],
            [0.0, 0.02, 0.03],
        ]
    )
    risk_aversion = 1.3
    budget = 2
    penalty = 0.7
    operator = _cost_operator(mu, cov, budget, risk_aversion, penalty)

    for bits in product((0, 1), repeat=len(mu)):
        selection = np.asarray(bits, dtype=float)
        basis_index = sum(bit << i for i, bit in enumerate(bits))
        state = Statevector.from_int(basis_index, 2 ** len(mu))
        actual = state.expectation_value(operator).real
        expected = (
            risk_aversion * selection @ cov @ selection
            - selection @ mu
            + penalty * (selection.sum() - budget) ** 2
        )
        assert np.isclose(actual, expected)


def test_cached_or_compute_calculates_a_cache_miss_once(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(qaoa, "DATA_DIR", tmp_path)
    calculations = []

    def fake_precompute(cache_path, dataset_id, settings_override):
        calculations.append((dataset_id, settings_override["risk_aversion"]))
        tickers, mu, cov = qaoa.get_arrays(dataset_id)
        result = {
            "algorithm": "qaoa",
            "risk_aversion": settings_override["risk_aversion"],
        }
        cache = {
            "dataset_id": dataset_id,
            "fingerprint": qaoa._fingerprint(
                tickers, mu, cov, settings_override, dataset_id
            ),
            "settings": settings_override,
            "result": result,
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
        return cache

    monkeypatch.setattr(qaoa, "precompute_default", fake_precompute)

    first = qaoa.get_cached_or_compute("synthetic", risk_aversion=2.5)
    second = qaoa.get_cached_or_compute("synthetic", risk_aversion=2.5)

    assert first == second == {"algorithm": "qaoa", "risk_aversion": 2.5}
    assert calculations == [("synthetic", 2.5)]
