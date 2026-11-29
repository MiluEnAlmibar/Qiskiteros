"""Checks for the real-data (yfinance) datasets and ``make_instance``.

    uv run --with pytest pytest tests -q
"""

import json

import numpy as np
import pytest

from quantum import portfolio_data_yfinance as pdy
from quantum.portfolio_data import approximation_ratio, objective
from quantum.portfolio_qaoa import (basis_bits, check_against_qiskit, energies, random_baseline,
                                    run_qaoa, safe_penalty, sample_counts, sample_metrics)

LEVELS = ("beginner", "intermediate")
BEGINNER_KEYS = {"name", "n_assets", "budget", "risk_factor", "assets", "mu", "sigma", "optimal",
                 "top_feasible", "second_best_value", "worst_feasible_value", "relative_gap",
                 "num_feasible", "penalty_threshold", "baselines"}


@pytest.mark.parametrize("level", LEVELS)
def test_splits_and_schema(level):
    insts = pdy.load_split(level)
    assert len(insts) == 30
    assert {s: len(pdy.load_split(level, s)) for s in ("train", "val", "test")} == \
        {"train": 18, "val": 6, "test": 6}
    for inst in insts.values():
        assert BEGINNER_KEYS <= inst.keys()
        n, K = inst["n_assets"], inst["budget"]
        assert inst["mu"].shape == (n,) and inst["sigma"].shape == (n, n)
        assert inst["returns_in_sample"].shape[1] == n
        assert inst["returns_out_of_sample"].shape == (pdy.T_OUT, n)
        assert 2 <= K <= n // 2 and len(inst["optimal"]["selected"]) == K
        assert ("sector_constrained" in inst) == (level == "intermediate")


@pytest.mark.parametrize("level", LEVELS)
def test_ground_truth_is_exact(level):
    for inst in pdy.load_split(level).values():
        pdy.verify(inst)  # optimum, threshold, worst, baselines, sector variant


@pytest.mark.parametrize("level", LEVELS)
def test_brute_force_and_relaxation(level):
    for inst in pdy.load_split(level).values():
        X = basis_bits(inst["n_assets"])
        E = energies(inst, 1.01 * inst["penalty_threshold"])
        assert list(np.flatnonzero(X[np.argmin(E)])) == inst["optimal"]["selected"]
        # the relaxation is a lower bound on the binary optimum
        rel = inst["relaxation"]
        assert rel["value"] <= inst["optimal"]["value"] + 1e-9
        assert abs(sum(rel["x"]) - inst["budget"]) < 1e-4
        assert safe_penalty(inst) >= inst["penalty_threshold"]
        for b in inst["classical_baselines"].values():
            x = np.zeros(inst["n_assets"]); x[b["selected"]] = 1
            v = objective(x, inst["mu"], inst["sigma"], inst["risk_factor"])
            assert abs(v - b["value"]) < 1e-9
            assert abs(approximation_ratio(v, inst) - b["ratio"]) < 1e-6


def test_sector_variant():
    for inst in pdy.load_split("intermediate").values():
        sc = pdy.as_sector_instance(inst)
        sectors, cap = np.asarray(inst["sectors"]), sc["max_per_sector"]
        assert np.bincount(sectors[sc["optimal"]["selected"]]).max() <= cap
        assert np.bincount(sectors[inst["optimal"]["selected"]]).max() > cap  # it binds
        assert inst["optimal"]["value"] < sc["optimal"]["value"]
        assert approximation_ratio(sc["optimal"]["value"], sc) == 1.0


def test_qiskit_compatibility():
    """Hamiltonian, simulator and metrics agree with Qiskit (n <= 10: dense matrices)."""
    for name, inst in pdy.load_split("beginner").items():
        if name.endswith("_00"):
            check_against_qiskit(inst, lam=1.1 * inst["penalty_threshold"])


def test_qaoa_runs_and_beats_random():
    inst = next(iter(pdy.load_split("beginner", "test").values()))
    res = run_qaoa(inst, 2, 2 * inst["penalty_threshold"], n_starts=3, maxiter=500)
    m = sample_metrics(sample_counts(res["probs"], 20000), inst)
    p0 = run_qaoa(inst, 0, 2 * inst["penalty_threshold"])
    assert res["energy"] < p0["energy"]
    assert m["valid_fraction"] > 0 and 0 <= m["mean_ratio_valid"] <= 1
    assert 0 < random_baseline(inst) < 1


def test_temporal_split_has_no_leakage():
    months = json.loads(pdy.PATHS["beginner"].read_text())["months"]
    for level in LEVELS:
        insts = pdy.load_split(level)
        w = {s: [i["window"] for i in insts.values() if i["split"] == s] for s in ("train", "val", "test")}
        val_start = min(x["out_of_sample"][0] for x in w["val"])
        test_start = min(x["out_of_sample"][0] for x in w["test"])
        assert all(x["out_of_sample"][1] < val_start for x in w["train"])
        assert all(x["out_of_sample"][1] < test_start for x in w["val"])
        assert all(x["in_sample"][1] < test_start for x in w["test"])
        assert all(x["out_of_sample"][1] == months[1] for x in w["test"])


def test_returns_match_prices_csv():
    months, tickers, R = pdy.load_returns()
    for inst in pdy.load_split("beginner").values():
        a = months.index(inst["window"]["in_sample"][0])
        b = months.index(inst["window"]["out_of_sample"][0])
        cols = [tickers.index(t) for t in inst["tickers"]]
        assert np.array_equal(inst["returns_in_sample"], R[a:b][:, cols])
        assert np.array_equal(inst["returns_out_of_sample"], R[b:b + pdy.T_OUT][:, cols])
        assert np.allclose(inst["mu"], np.round(R[a:b][:, cols].mean(0), 6))


def test_regeneration_is_reproducible():
    """Regenerating offline from the cached CSV gives exactly the stored file."""
    new = pdy.generate_level("beginner", *pdy.load_returns())
    assert json.loads(json.dumps(new)) == json.loads(pdy.PATHS["beginner"].read_text())


def test_make_instance_used_in_beginner_notebook():
    inst = pdy.make_instance(["AAPL", "JPM", "JNJ", "XOM", "KO", "GLD"], "2019-11", "2024-10", K=3, q=3)
    pdy.verify(inst)
    assert [inst["tickers"][i] for i in inst["optimal"]["selected"]] == ["AAPL", "JNJ", "GLD"]
    assert inst["returns_in_sample"].shape == (60, 6) and inst["returns_out_of_sample"].shape == (24, 6)
    with pytest.raises(ValueError):
        pdy.make_instance(["AAPL", "SPY"], "2019-11", "2024-10", K=1, q=1)
