"""Synthetic, *reliable* portfolio-selection instances (Beginner and Intermediate levels).

Problem (binary, budget-constrained mean-variance):

    minimize    f(x) = q * x^T Sigma x - mu^T x
    subject to  sum(x) == K,   x in {0,1}^n

The data is not meant to be realistic; it is meant to be trustworthy for
testing a QAOA pipeline. Every generated instance is guaranteed to satisfy:

* Sigma is symmetric positive definite (factor model + idiosyncratic noise).
* All numbers are rounded *before* the ground truth is computed, so the stored
  optimum is exact for the stored data (no float drift between file and code).
* The feasible optimum is unique, with a clear relative gap to the 2nd best.
* The problem is non-trivial: the optimum is neither "top-K by return" nor
  "lowest-risk K subset", so risk and return genuinely compete.

Each instance also stores, from exhaustive enumeration:

* ``optimal`` / ``top_feasible``: best feasible selections and their values.
* ``worst_feasible_value``: to compute a normalised approximation ratio
      r(x) = (f_worst - f(x)) / (f_worst - f_opt)   (1 = optimal, 0 = worst)
* ``penalty_threshold``: the exact minimum lambda such that the ground state of
      f(x) + lambda * (sum(x) - K)^2
  over ALL 2^n bitstrings is the feasible optimum. lambda below it => the
  penalised Hamiltonian's ground state is infeasible. Ideal for the
  penalty-strength study.

Usage:
    uv run python -m quantum.portfolio_data                 # writes data/portfolio_beginner.json
    uv run python -m quantum.portfolio_data intermediate    # writes data/portfolio_intermediate.json
    from quantum.portfolio_data import load_instances        # in the notebook
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "portfolio_beginner.json"

# (name, n_assets, budget K, seed). Sizes chosen so statevector simulation is fast.
BEGINNER_SPECS = [
    ("tiny", 4, 2, 11),
    ("small", 6, 3, 22),
    ("medium", 8, 4, 33),
    ("large", 10, 4, 44),
]

RISK_FACTOR = 0.5
MIN_REL_GAP = 0.05  # (f_2nd - f_opt) / (f_worst - f_opt) must exceed this

# Intermediate level: larger and/or more tightly constrained. With C(n, K) in the
# thousands a 5 % gap almost never happens, so the gap requirement is relaxed to 1 %
# (harder instances: many near-optimal portfolios). The optimum is also required to
# differ from the greedy solution, otherwise the obvious heuristic already solves it.
INTERMEDIATE_PATH = DEFAULT_PATH.with_name("portfolio_intermediate.json")
INTERMEDIATE_SPECS = [
    ("m12", 12, 6, 55),   #   924 feasible
    ("t16", 16, 3, 66),   #   560 feasible out of 65 536: tight constraint
    ("h16", 16, 8, 77),   # 12 870 feasible
    ("x20", 20, 5, 88),   # 15 504 feasible out of ~10^6
]
INTERMEDIATE_MIN_REL_GAP = 0.01


# --------------------------------------------------------------------------- #
# Objective helpers (use these in your code so everyone evaluates the same f)
# --------------------------------------------------------------------------- #
def objective(x, mu, sigma, q):
    x = np.asarray(x, dtype=float)
    return float(q * x @ sigma @ x - mu @ x)


def penalized_objective(x, mu, sigma, q, K, lam):
    x = np.asarray(x, dtype=float)
    return objective(x, mu, sigma, q) + lam * (x.sum() - K) ** 2


def greedy_selection(mu, sigma, q, K):
    """Add, K times, the asset that lowers f the most (the obvious classical heuristic)."""
    x = np.zeros(len(mu))
    for _ in range(K):
        free = np.flatnonzero(x == 0)
        vals = []
        for i in free:
            x[i] = 1
            vals.append(objective(x, mu, sigma, q))
            x[i] = 0
        x[free[int(np.argmin(vals))]] = 1
    return [int(i) for i in np.flatnonzero(x)]


def approximation_ratio(value, inst):
    """1.0 = optimal feasible value, 0.0 = worst feasible value."""
    f_opt = inst["optimal"]["value"]
    f_worst = inst["worst_feasible_value"]
    return (f_worst - value) / (f_worst - f_opt)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def _random_data(n, rng):
    """Factor-model covariance and returns loosely tied to risk."""
    n_factors = 2
    loadings = rng.normal(0.0, 0.12, size=(n, n_factors))
    idio = rng.uniform(0.005, 0.03, size=n)
    sigma = loadings @ loadings.T + np.diag(idio)
    vol = np.sqrt(np.diag(sigma))
    # Higher risk -> somewhat higher return, plus noise: makes the trade-off real.
    mu = 0.02 + 0.4 * vol + rng.normal(0.0, 0.02, size=n)
    mu = np.clip(mu, 0.005, None)
    # Round first; ground truth is computed on these exact numbers.
    sigma = np.round((sigma + sigma.T) / 2, 4)
    mu = np.round(mu, 4)
    return mu, sigma


def _enumerate(mu, sigma, q, K):
    n = len(mu)
    # Same order as itertools.product([0, 1], repeat=n), vectorised for n ~ 20.
    k = np.arange(2**n)
    all_x = ((k[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(float)
    f = q * np.einsum("bi,ij,bj->b", all_x, sigma, all_x) - all_x @ mu
    viol = all_x.sum(axis=1) - K
    return all_x, f, viol


def _ground_truth(mu, sigma, q, K):
    all_x, f, viol = _enumerate(mu, sigma, q, K)
    feas = viol == 0
    fx, ff = all_x[feas], f[feas]
    order = np.argsort(ff)
    f_opt, f_2nd, f_worst = ff[order[0]], ff[order[1]], ff[order[-1]]

    # Exact penalty threshold: need f(x) + lam*d^2 > f_opt for every infeasible x.
    inf = ~feas
    lam_needed = (f_opt - f[inf]) / viol[inf] ** 2
    penalty_threshold = max(0.0, float(lam_needed.max()))

    def sel(x):
        return [int(i) for i in np.flatnonzero(x)]

    top = [
        {"selected": sel(fx[i]), "bitstring": "".join(str(int(b)) for b in fx[i]),
         "value": round(float(ff[i]), 10)}
        for i in order[:5]
    ]
    rel_gap = (f_2nd - f_opt) / (f_worst - f_opt)

    top_return = sorted(np.argsort(-mu)[:K].tolist())
    risk_only = fx[np.argmin(np.einsum("bi,ij,bj->b", fx, sigma, fx))]
    return {
        "optimal": top[0],
        "top_feasible": top,
        "second_best_value": round(float(f_2nd), 10),
        "worst_feasible_value": round(float(f_worst), 10),
        "relative_gap": round(float(rel_gap), 6),
        "num_feasible": int(feas.sum()),
        "penalty_threshold": round(penalty_threshold, 10),
        "baselines": {
            "top_k_by_return": top_return,
            "min_risk_k_subset": sel(risk_only),
        },
    }


def generate_instance(name, n, K, seed, q=RISK_FACTOR, max_tries=500, min_rel_gap=MIN_REL_GAP,
                      require_greedy_miss=False):
    rng = np.random.default_rng(seed)
    for attempt in range(max_tries):
        mu, sigma = _random_data(n, rng)
        if np.linalg.eigvalsh(sigma).min() <= 1e-6:
            continue
        gt = _ground_truth(mu, sigma, q, K)
        opt = gt["optimal"]["selected"]
        if gt["relative_gap"] < min_rel_gap:
            continue
        if opt == gt["baselines"]["top_k_by_return"] or opt == gt["baselines"]["min_risk_k_subset"]:
            continue
        if require_greedy_miss:
            gt["baselines"]["greedy"] = greedy_selection(mu, sigma, q, K)
            if gt["baselines"]["greedy"] == opt:
                continue
        return {
            "name": name,
            "n_assets": n,
            "budget": K,
            "risk_factor": q,
            "seed": seed,
            "attempt": attempt,
            "assets": [f"A{i}" for i in range(n)],
            "mu": mu.tolist(),
            "sigma": sigma.tolist(),
            **gt,
        }
    raise RuntimeError(f"Could not generate a valid instance for {name}")


def generate_all(specs=BEGINNER_SPECS, min_rel_gap=MIN_REL_GAP, require_greedy_miss=False):
    return {
        "description": "Synthetic budget-constrained portfolio selection. "
                       "min q*x^T Sigma x - mu^T x  s.t. sum(x)=K. "
                       "Bitstrings: character i = asset i (NOT Qiskit little-endian).",
        "instances": [generate_instance(*s, min_rel_gap=min_rel_gap,
                                       require_greedy_miss=require_greedy_miss) for s in specs],
    }


# --------------------------------------------------------------------------- #
# I/O and verification
# --------------------------------------------------------------------------- #
def load_instances(path=DEFAULT_PATH):
    """Return {name: instance} with mu/sigma as numpy arrays."""
    data = json.loads(Path(path).read_text())
    out = {}
    for inst in data["instances"]:
        inst = dict(inst)
        inst["mu"] = np.array(inst["mu"])
        inst["sigma"] = np.array(inst["sigma"])
        out[inst["name"]] = inst
    return out


def verify(inst):
    """Recompute everything from the stored mu/sigma and assert it matches."""
    mu, sigma, q, K = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"]
    assert np.allclose(sigma, sigma.T)
    assert np.linalg.eigvalsh(sigma).min() > 0
    gt = _ground_truth(mu, sigma, q, K)
    assert gt["optimal"]["selected"] == inst["optimal"]["selected"]
    assert abs(gt["optimal"]["value"] - inst["optimal"]["value"]) < 1e-9
    assert abs(gt["penalty_threshold"] - inst["penalty_threshold"]) < 1e-9
    x = np.zeros(len(mu))
    x[inst["optimal"]["selected"]] = 1
    lam = inst["penalty_threshold"]
    all_x, f, viol = _enumerate(mu, sigma, q, K)
    # Just above threshold the penalised ground state is the feasible optimum...
    pen = f + 1.01 * lam * viol ** 2 if lam > 0 else f
    assert np.array_equal(all_x[np.argmin(pen)], x)
    # ...and just below it, it is not (if the threshold is non-trivial).
    if lam > 0:
        assert not np.array_equal(all_x[np.argmin(f + 0.99 * lam * viol ** 2)], x)


def main(path=DEFAULT_PATH, specs=BEGINNER_SPECS, min_rel_gap=MIN_REL_GAP,
         require_greedy_miss=False):
    data = generate_all(specs, min_rel_gap, require_greedy_miss)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    for inst in load_instances(path).values():
        verify(inst)
        print(f"{inst['name']:>6}: n={inst['n_assets']:2d} K={inst['budget']} "
              f"opt={inst['optimal']['selected']} f*={inst['optimal']['value']:.5f} "
              f"gap={inst['relative_gap']:.3f} lambda_min={inst['penalty_threshold']:.5f} "
              f"| top-K-return={inst['baselines']['top_k_by_return']}")
    print(f"Wrote and verified {path}")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["intermediate"]:
        main(INTERMEDIATE_PATH, INTERMEDIATE_SPECS, INTERMEDIATE_MIN_REL_GAP, require_greedy_miss=True)
    else:
        main()
