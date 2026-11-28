"""Tests for the Qiskit QAOA cost Hamiltonian."""

from __future__ import annotations

from itertools import product

import numpy as np
from qiskit.quantum_info import Statevector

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
