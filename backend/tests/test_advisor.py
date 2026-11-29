"""Tests for the feasible-swap QAOA advisor."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from app import advisor, advisor_cache
from app.universe import get_arrays


def test_w_state_preparation_is_uniform() -> None:
    circuit = QuantumCircuit(5)
    advisor._prepare_w_state(circuit, list(range(5)))

    probabilities = Statevector(circuit).probabilities()
    support = np.flatnonzero(probabilities > 1e-10)

    assert len(support) == 5
    assert np.allclose(probabilities[support], np.full(5, 0.2))
    assert all(mask.bit_count() == 1 for mask in support)


def test_swap_cost_operator_matches_equal_weight_portfolio_energy() -> None:
    mu = np.array([0.08, 0.12, 0.05, 0.10])
    cov = np.array(
        [
            [0.04, 0.01, 0.00, 0.01],
            [0.01, 0.09, 0.02, 0.00],
            [0.00, 0.02, 0.03, 0.01],
            [0.01, 0.00, 0.01, 0.05],
        ]
    )
    held = [0, 1]
    operator = advisor._swap_cost_operator(mu, cov, held, risk_aversion=1.0)

    for sell in held:
        for buy in [2, 3]:
            mask = (1 << sell) | (1 << buy)
            state = Statevector.from_int(mask, 2 ** len(mu))
            actual = state.expectation_value(operator).real
            selected = np.zeros(len(mu))
            selected[held] = 1.0
            selected[sell] = 0.0
            selected[buy] = 1.0
            expected = 0.5 * (selected @ cov @ selected) - selected @ mu
            assert np.isclose(actual, expected)


def test_advisor_applies_only_improving_one_for_one_swaps() -> None:
    result = advisor.recommend(
        tickers=["OLD", "NEW"],
        mu=np.array([0.01, 0.20]),
        cov=np.diag([0.04, 0.01]),
        holdings=["OLD"],
        max_swaps=2,
    )

    assert result["current_tickers"] == ["OLD"]
    assert result["recommended_tickers"] == ["NEW"]
    assert result["swaps"][0]["sell_ticker"] == "OLD"
    assert result["swaps"][0]["buy_ticker"] == "NEW"
    assert result["swaps"][0]["utility_after"] > result["swaps"][0]["utility_before"]
    assert len(result["swaps"]) == 1


def test_classical_advisor_selects_exact_best_sequential_swaps() -> None:
    tickers = ["OLD", "KEEP", "BETTER", "BEST"]
    mu = np.array([0.01, 0.06, 0.12, 0.20])
    cov = np.diag([0.04, 0.03, 0.02, 0.01])

    result = advisor.recommend_classical(
        tickers=tickers,
        mu=mu,
        cov=cov,
        holdings=["OLD", "KEEP"],
        max_swaps=2,
    )

    assert result["algorithm"] == "classical_exact_swap_search"
    assert result["recommended_tickers"] == ["BETTER", "BEST"]
    assert [(move["sell_ticker"], move["buy_ticker"]) for move in result["swaps"]] == [
        ("OLD", "BEST"),
        ("KEEP", "BETTER"),
    ]
    assert result["after"]["utility"] > result["before"]["utility"]


def test_classical_advisor_can_apply_three_sequential_swaps() -> None:
    tickers = ["A", "B", "C", "D", "E", "F"]
    mu = np.array([0.01, 0.02, 0.03, 0.20, 0.30, 0.40])
    cov = np.zeros((len(tickers), len(tickers)))

    result = advisor.recommend_classical(
        tickers=tickers,
        mu=mu,
        cov=cov,
        holdings=["A", "B", "C"],
        max_swaps=3,
    )

    assert len(result["swaps"]) == 3
    assert result["recommended_tickers"] == ["D", "E", "F"]


def test_classical_advisor_default_result_is_cached(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(advisor_cache, "CACHE_DIR", tmp_path)
    tickers, mu, cov = get_arrays("msci_top25")
    holdings = tickers[:5]
    result, first_cache_hit = advisor_cache.get_cached_or_compute_with_status(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.0
    )

    compute_classical = advisor.recommend_classical
    recomputations = 0

    def count_recomputation(*args, **kwargs):
        nonlocal recomputations
        recomputations += 1
        return compute_classical(*args, **kwargs)

    monkeypatch.setattr(advisor, "recommend_classical", count_recomputation)
    cached_result, second_cache_hit = advisor_cache.get_cached_or_compute_with_status(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.0
    )
    advisor_cache.get_cached_or_compute(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.5
    )

    assert cached_result == result
    assert first_cache_hit is False
    assert second_cache_hit is True
    assert recomputations == 1


def test_qaoa_advisor_result_is_cached_and_invalidated_by_settings(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(advisor_cache, "QAOA_CACHE_DIR", tmp_path)
    tickers, mu, cov = get_arrays("msci_top25")
    holdings = tickers[:5]
    computations = []

    def fake_recommend(tickers, mu, cov, holdings, max_swaps, risk_aversion):
        computations.append((max_swaps, risk_aversion))
        return {
            "algorithm": "qaoa_feasible_swap",
            "risk_aversion": risk_aversion,
        }

    monkeypatch.setattr(advisor, "recommend", fake_recommend)
    result, first_cache_hit = advisor_cache.get_cached_qaoa_or_compute_with_status(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.0
    )
    cached_result, second_cache_hit = advisor_cache.get_cached_qaoa_or_compute_with_status(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.0
    )
    changed_settings = advisor_cache.get_cached_qaoa_or_compute(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.5
    )
    monkeypatch.setattr(advisor, "MAX_ITERATIONS", advisor.MAX_ITERATIONS + 1)
    changed_qaoa_configuration = advisor_cache.get_cached_qaoa_or_compute(
        "msci_top25", tickers, mu, cov, holdings, max_swaps=2, risk_aversion=1.0
    )

    assert cached_result == result
    assert first_cache_hit is False
    assert second_cache_hit is True
    assert changed_settings["risk_aversion"] == 1.5
    assert changed_qaoa_configuration == result
    assert computations == [(2, 1.0), (2, 1.5), (2, 1.0)]
