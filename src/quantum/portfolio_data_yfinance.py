"""Portfolio instances built from REAL monthly prices (Yahoo Finance via yfinance).

Same problem and per-instance schema as ``quantum.portfolio_data``:

    minimize    f(x) = q * x^T Sigma x - mu^T x
    subject to  sum(x) == K,   x in {0,1}^n

so every tool in ``quantum.portfolio_qaoa`` works unchanged. mu (sample mean)
and Sigma (sample covariance) are estimated from real MONTHLY returns, so they
carry estimation noise and live on small scales (mu ~ 1e-2, Sigma ~ 1e-3):
normalise gamma, or nothing transfers between instances. The "quirks" are real:
GOOG/GOOGL are almost the same asset, V/MA and KO/PEP are highly correlated,
GLD and TLT behave as hedges, TSLA/NVDA are high-volatility outliers, and some
windows include the 2020 crash or the 2022 drawdown.

There is no filtering on the gap: some instances have near-ties, and a cheap
classical heuristic often finds the optimum. The only rejections are exact
ties (the optimum must be well defined), a non-PD Sigma, and a penalty
threshold below 1 % of the objective range (lambda sweeps need a non-zero one).
All numbers are rounded BEFORE the ground truth is computed, so it is exact for
the stored data.

Reproducibility: prices are downloaded ONCE and cached in
``data/raw/yfinance_monthly_close.csv``; instances are built from that file, so
re-running without ``--download`` gives byte-identical datasets offline.
Yahoo data gets revised and the API changes, so the CSV, not Yahoo, is the
source of truth.

Splits are TEMPORAL (no peeking into the future):
* test : out-of-sample = the last 24 complete months of the file,
* val  : out-of-sample = the 24 months before that,
* train: whole window (in-sample + out-of-sample) ends before the val
         out-of-sample period starts; start date drawn at random.
Within a split, instances differ in tickers, K, q and in-sample length.

Known biases (worth mentioning in a write-up):
* Survivorship bias: the universe is today's large caps, picked with hindsight.
* Monthly data, adjusted close (dividends and splits included).

Fields on top of the beginner schema (optimal, top_feasible, worst_feasible_value,
penalty_threshold, baselines, ...):
* ``split``, ``tickers`` (= ``assets``), ``sectors`` / ``sector_names``, ``window``.
* ``returns_in_sample`` (T_in x n) used to estimate mu/Sigma, and
  ``returns_out_of_sample`` (24 x n), to check how a portfolio did afterwards.
* ``relaxation``: convex continuous relaxation (0 <= x <= 1, sum x = K), for
  warm-start QAOA.
* ``classical_baselines``: top-K by return, min-risk, greedy, greedy + 1-swap
  local search, rounded relaxation; value and approximation ratio of each.
* ``difficulty``: relative gap, number of portfolios with ratio >= 0.95,
  condition number of Sigma, lambda threshold / objective range, and which
  baselines hit the optimum.
* ``stats`` (annualised return/vol, beta to SPY) and ``quirks``, detected from
  the in-sample data: twin (corr > 0.9), hedge (beta < 0.2), lottery (vol > 2x
  the median of the instance), negative_mean.
* ``sector_constrained`` (intermediate only): the same instance with an extra,
  *binding* limit ``sum_{i in sector s} x_i <= max_per_sector``, with its own
  exact optimum, worst value, relaxation and baselines (its penalty threshold
  depends on the encoding, so it is not stored). ``as_sector_instance`` scores
  against it.

Usage:
    uv run python -m quantum.portfolio_data_yfinance --download   # fetch prices + build
    uv run python -m quantum.portfolio_data_yfinance              # build from cached CSV
    from quantum.portfolio_data_yfinance import load_split, make_instance
    train = load_split("beginner", "train")
    inst = make_instance(["AAPL", "JNJ", "GLD", "XOM"], "2019-11", "2024-10", K=2, q=3)
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from quantum.portfolio_data import verify as verify_budget_only

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PRICES_CSV = DATA_DIR / "raw" / "yfinance_monthly_close.csv"
PATHS = {
    "beginner": DATA_DIR / "portfolio_yfinance_beginner.json",
    "intermediate": DATA_DIR / "portfolio_yfinance_intermediate.json",
}
START = "2011-12-01"  # first return = Jan 2012
MARKET = "SPY"        # market proxy for betas; not part of the investable universe

# Per level: asset counts, instances per size and split, sectors, in-sample length.
LEVELS = {
    "beginner": {"sizes": [6, 8, 10], "splits": {"train": 6, "val": 2, "test": 2},
                 "n_sectors": (2, 3), "t_in": (48, 72), "sector_cap": False},
    "intermediate": {"sizes": [12, 14, 16], "splits": {"train": 6, "val": 2, "test": 2},
                     "n_sectors": (3, 4), "t_in": (36, 72), "sector_cap": True},
}
T_OUT = 24             # out-of-sample months stored with every instance
NEAR_OPT_RATIO = 0.95  # "near-optimal" = approximation ratio >= this
TIE_TOL = 1e-9
# Reject instances whose exact penalty threshold is ~0 (the unconstrained minimum
# already has K assets): "lambda = factor x threshold" sweeps would have no penalty.
MIN_LAMBDA_OVER_RANGE = 0.01

UNIVERSE = {
    "Tech": ["AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "ORCL", "INTC", "ADBE"],
    "Financials": ["JPM", "BAC", "GS", "V", "MA", "BRK-B"],
    "Health": ["JNJ", "PFE", "UNH", "MRK", "ABT"],
    "Consumer": ["KO", "PEP", "PG", "WMT", "MCD", "AMZN", "TSLA", "NKE"],
    "Energy": ["XOM", "CVX", "COP", "SLB"],
    "Industrials": ["CAT", "BA", "HON", "UPS"],
    "Utilities": ["NEE", "DUK", "SO"],
    "Defensive": ["GLD", "SLV", "TLT"],
}
SECTOR_OF = {t: s for s, ts in UNIVERSE.items() for t in ts}
SEED = {"beginner": 7_2026_0, "intermediate": 7_2026_1}


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def download_prices(path=PRICES_CSV):
    """Fetch monthly adjusted closes for the universe + SPY and cache them as CSV."""
    import yfinance as yf

    tickers = [t for ts in UNIVERSE.values() for t in ts] + [MARKET]
    first_of_month = date.today().replace(day=1).isoformat()  # drop the incomplete month
    df = yf.download(tickers, start=START, end=first_of_month, interval="1mo",
                     auto_adjust=True, progress=False)["Close"]
    df = df[tickers].dropna(how="all")
    missing = df.columns[df.isna().any()].tolist()
    if missing:
        raise RuntimeError(f"Incomplete history for {missing}; drop them from UNIVERSE")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.index = df.index.strftime("%Y-%m")
    df.round(6).to_csv(path, index_label="month")
    print(f"Saved {df.shape[0]} months x {df.shape[1]} tickers to {path.relative_to(DATA_DIR.parent)}")


def load_returns(path=PRICES_CSV):
    """(months, tickers, R) with R[t, j] = simple monthly return, rounded to 1e-4."""
    import pandas as pd

    px = pd.read_csv(path, index_col="month")
    R = (px / px.shift(1) - 1).iloc[1:]
    return R.index.tolist(), R.columns.tolist(), np.round(R.to_numpy(), 4)


# --------------------------------------------------------------------------- #
# Exact ground truth and baselines
# --------------------------------------------------------------------------- #
def _all_bits(n):
    """Row k = asset selection of basis state k; asset i selected iff (k >> i) & 1."""
    k = np.arange(2**n)
    return ((k[:, None] >> np.arange(n)) & 1).astype(np.int8)


def _all_objectives(X, mu, sigma, q):
    f = np.empty(len(X))
    for s in range(0, len(X), 1 << 14):  # chunked to keep memory flat
        Xc = X[s:s + (1 << 14)].astype(float)
        f[s:s + len(Xc)] = q * np.einsum("bi,ij,bj->b", Xc, sigma, Xc) - Xc @ mu
    return f


def _sel(x):
    return [int(i) for i in np.flatnonzero(x)]


def _bitstring(x):
    return "".join(str(int(b)) for b in x)  # character i = asset i


def _feasible_mask(X, K, sectors=None, cap=None):
    ok = X.sum(axis=1) == K
    if cap is not None:
        for s in np.unique(sectors):
            ok &= X[:, sectors == s].sum(axis=1) <= cap
    return ok


def _ground_truth(X, f, feas):
    fx, ff = X[feas], f[feas]
    order = np.argsort(ff, kind="stable")
    f_opt, f_2nd, f_worst = ff[order[0]], ff[order[1]], ff[order[-1]]
    ratio = (f_worst - ff) / (f_worst - f_opt)
    top = [{"selected": _sel(fx[i]), "bitstring": _bitstring(fx[i]), "value": round(float(ff[i]), 12)}
           for i in order[:5]]
    return {
        "optimal": top[0],
        "top_feasible": top,
        "second_best_value": round(float(f_2nd), 12),
        "worst_feasible_value": round(float(f_worst), 12),
        "relative_gap": round(float((f_2nd - f_opt) / (f_worst - f_opt)), 6),
        "num_feasible": int(feas.sum()),
        "num_near_optimal": int((ratio >= NEAR_OPT_RATIO).sum()),
    }, f_2nd - f_opt


def _penalty_threshold(X, f, K, f_opt):
    viol = X.sum(axis=1).astype(float) - K
    inf = viol != 0
    return max(0.0, float(((f_opt - f[inf]) / viol[inf] ** 2).max()))


def _relaxation(mu, sigma, q, K, sectors=None, cap=None):
    """Convex QP: min q x'Sx - mu'x, 0<=x<=1, sum x = K (+ sector caps)."""
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda x: x.sum() - K, "jac": lambda x: np.ones(n)}]
    if cap is not None:
        for s in np.unique(sectors):
            m = (sectors == s).astype(float)
            cons.append({"type": "ineq", "fun": lambda x, m=m: cap - m @ x, "jac": lambda x, m=m: -m})
    res = minimize(lambda x: q * x @ sigma @ x - mu @ x, np.full(n, K / n),
                   jac=lambda x: 2 * q * sigma @ x - mu, bounds=[(0, 1)] * n,
                   constraints=cons, method="SLSQP", options={"ftol": 1e-14, "maxiter": 500})
    x = np.clip(res.x, 0, 1)
    return {"x": np.round(x, 6).tolist(), "value": round(float(q * x @ sigma @ x - mu @ x), 12)}


def _classical_baselines(mu, sigma, q, K, f_opt, f_worst, relax_x, sectors=None, cap=None):
    """Cheap heuristics a QAOA result should be compared against."""
    n = len(mu)
    obj = lambda S: float(q * sigma[np.ix_(S, S)].sum() - mu[S].sum()) if S else 0.0

    def ok(S):
        if cap is None:
            return True
        return all(np.sum(sectors[S] == s) <= cap for s in np.unique(sectors))

    def fill_by(priority):  # take assets in priority order, respecting caps
        S = []
        for i in priority:
            if len(S) < K and ok(S + [int(i)]):
                S.append(int(i))
        return sorted(S)

    greedy = []
    for _ in range(K):
        cand = [i for i in range(n) if i not in greedy and ok(greedy + [i])]
        greedy.append(min(cand, key=lambda i: obj(greedy + [i])))
    local = list(greedy)
    while True:  # best-improvement 1-swap local search
        best, move = obj(local), None
        for a in local:
            for b in range(n):
                if b in local:
                    continue
                S = [i for i in local if i != a] + [b]
                if ok(S) and obj(S) < best - 1e-15:
                    best, move = obj(S), S
        if move is None:
            break
        local = move

    # min-risk: exact over the feasible set (brute force, small n)
    from itertools import combinations
    risk = min((list(c) for c in combinations(range(n), K) if ok(list(c))),
               key=lambda S: sigma[np.ix_(S, S)].sum())

    out = {}
    for name, S in [("top_k_by_return", fill_by(np.argsort(-mu, kind="stable"))),
                    ("min_risk_k_subset", sorted(risk)),
                    ("greedy", sorted(greedy)),
                    ("greedy_local_search", sorted(local)),
                    ("relaxation_rounded", fill_by(np.argsort(-np.asarray(relax_x), kind="stable")))]:
        v = obj(S)
        out[name] = {"selected": S, "value": round(v, 12),
                     "ratio": round((f_worst - v) / (f_worst - f_opt), 6)}
    return out


def _solve(mu, sigma, q, K, X, f, sectors=None, cap=None):
    feas = _feasible_mask(X, K, sectors, cap)
    gt, abs_gap = _ground_truth(X, f, feas)
    f_opt, f_worst = gt["optimal"]["value"], gt["worst_feasible_value"]
    relax = _relaxation(mu, sigma, q, K, sectors, cap)
    base = _classical_baselines(mu, sigma, q, K, f_opt, f_worst, relax["x"], sectors, cap)
    gt["relaxation"] = relax
    gt["classical_baselines"] = base
    gt["_abs_gap"] = abs_gap
    return gt


def build_instance(R_in, R_out, sectors, K, q, sector_cap, meta, X=None):
    """Turn a return history into a verified instance, or None if it must be rejected.

    ``R_in`` (T_in x n) is used to estimate mu/Sigma; ``R_out`` is stored for
    out-of-sample checks. ``sectors`` are integer labels 0..S-1. ``meta`` is put
    first in the instance dict (name, level, split, assets, ...). Shared by the
    generators below and ``make_instance``.
    """
    n = R_in.shape[1]
    X = _all_bits(n) if X is None else X
    sectors = np.asarray(sectors)
    mu = np.round(R_in.mean(axis=0), 6)
    sigma = np.round(np.cov(R_in, rowvar=False), 7)
    sigma = (sigma + sigma.T) / 2
    eig = np.linalg.eigvalsh(sigma)
    if eig.min() <= 1e-7:
        return None

    f = _all_objectives(X, mu, sigma, q)
    gt = _solve(mu, sigma, q, K, X, f)
    if gt.pop("_abs_gap") < TIE_TOL:  # exact tie: optimum ill-defined
        return None
    f_opt = gt["optimal"]["value"]
    lam = _penalty_threshold(X, f, K, f_opt)
    f_range = gt["worst_feasible_value"] - f_opt
    if lam < MIN_LAMBDA_OVER_RANGE * f_range:  # lambda = factor * threshold would be ~0
        return None
    inst = {
        **meta,
        "n_assets": n, "budget": K, "risk_factor": q,
        "sectors": sectors.tolist(), "n_sectors": int(len(np.unique(sectors))),
        "units": "monthly returns",
        "mu": mu.tolist(), "sigma": sigma.tolist(),
        **gt,
        "penalty_threshold": round(lam, 12),
        "returns_in_sample": R_in.tolist(),
        "returns_out_of_sample": R_out.tolist(),
    }
    base = gt["classical_baselines"]
    inst["baselines"] = {k: base[k]["selected"] for k in ("top_k_by_return", "min_risk_k_subset")}
    inst["difficulty"] = {
        "relative_gap": gt["relative_gap"],
        "num_near_optimal": gt["num_near_optimal"],
        "sigma_condition_number": round(float(eig.max() / eig.min()), 2),
        "lambda_over_range": round(lam / f_range, 4),
        "baselines_hitting_optimum": [k for k, v in base.items()
                                      if v["selected"] == gt["optimal"]["selected"]],
    }

    if sector_cap:
        sc = _sector_variant(mu, sigma, q, K, X, f, sectors, gt["optimal"]["selected"])
        if sc is None:
            return None
        inst["sector_constrained"] = sc
    return inst


def _sector_variant(mu, sigma, q, K, X, f, sectors, opt):
    """Tightest diversification cap that still admits a feasible portfolio and binds."""
    n_sec = len(np.unique(sectors))
    sizes = np.bincount(sectors)
    cap = int(np.bincount(sectors[opt], minlength=n_sec).max()) - 1
    # feasible iff sum_s min(size_s, cap) >= K
    while cap >= 1 and np.minimum(sizes, cap).sum() < K:
        cap += 1
    if cap < 1 or cap >= np.bincount(sectors[opt], minlength=n_sec).max():
        return None  # cannot bind: re-draw
    gt = _solve(mu, sigma, q, K, X, f, sectors, cap)
    if gt.pop("_abs_gap") < TIE_TOL:
        return None
    return {"max_per_sector": cap, **gt}


# --------------------------------------------------------------------------- #
# Instances
# --------------------------------------------------------------------------- #
def _pick_tickers(n, n_sec, rng):
    sectors = list(rng.permutation(list(UNIVERSE)))
    chosen = sectors[:n_sec]
    while sum(len(UNIVERSE[s]) for s in chosen) < n:  # small sectors: add more
        chosen.append(sectors[len(chosen)])
    picks = [str(rng.choice(UNIVERSE[s])) for s in chosen]  # at least one per sector
    pool = [t for s in chosen for t in UNIVERSE[s] if t not in picks]
    picks += [str(t) for t in rng.choice(pool, size=n - len(picks), replace=False)]
    return sorted(picks, key=lambda t: (list(UNIVERSE).index(SECTOR_OF[t]), t))


def _quirks(R_in, tickers, mkt):
    out = []
    C = np.corrcoef(R_in, rowvar=False)
    n = len(tickers)
    out += [f"twin:{tickers[i]}~{tickers[j]}" for i in range(n) for j in range(i + 1, n) if C[i, j] > 0.9]
    beta = np.array([np.cov(R_in[:, j], mkt)[0, 1] / mkt.var(ddof=1) for j in range(n)])
    vol = R_in.std(axis=0, ddof=1)
    out += [f"hedge:{tickers[j]}" for j in range(n) if beta[j] < 0.2]
    out += [f"lottery:{tickers[j]}" for j in range(n) if vol[j] > 2 * np.median(vol)]
    out += [f"negative_mean:{tickers[j]}" for j in range(n) if R_in[:, j].mean() < 0]
    stats = {"annual_return": np.round(12 * R_in.mean(axis=0), 4).tolist(),
             "annual_vol": np.round(np.sqrt(12) * vol, 4).tolist(),
             "beta_spy": np.round(beta, 3).tolist()}
    return out, stats


def _window(split, M, t_in, rng):
    """Index ranges [a, b) in-sample and [b, c) out-of-sample for a split."""
    T = T_OUT
    test_b, val_b = M - T, M - 2 * T
    if split == "test":
        b = test_b
    elif split == "val":
        b = val_b
    else:  # train: the whole window must end before val's out-of-sample starts
        b = int(rng.integers(t_in, val_b - T + 1))
    if b - t_in < 0:
        raise ValueError("Not enough history for this in-sample length")
    return b - t_in, b, b + T


def generate_instance(name, level, n, split, seed, months, tickers_all, R_all, max_tries=200):
    cfg = LEVELS[level]
    rng = np.random.default_rng(seed)
    X = _all_bits(n)
    col = {t: j for j, t in enumerate(tickers_all)}
    mkt_all = R_all[:, col[MARKET]]
    for attempt in range(max_tries):
        n_sec = int(rng.integers(cfg["n_sectors"][0], cfg["n_sectors"][1] + 1))
        t_in = int(rng.integers(cfg["t_in"][0], cfg["t_in"][1] + 1))
        K = int(rng.integers(max(2, n // 4), n // 2 + 1))
        q = round(float(np.exp(rng.uniform(np.log(1.5), np.log(12.0))) / K), 4)
        tickers = _pick_tickers(n, n_sec, rng)
        a, b, c = _window(split, len(months), t_in, rng)

        R = R_all[:, [col[t] for t in tickers]]
        R_in, R_out = R[a:b], R[b:c]
        names = list(dict.fromkeys(SECTOR_OF[t] for t in tickers))
        sectors = [names.index(SECTOR_OF[t]) for t in tickers]
        quirks, stats = _quirks(R_in, tickers, mkt_all[a:b])
        meta = {"name": name, "level": level, "split": split, "seed": seed, "attempt": attempt,
                "source": "Yahoo Finance via yfinance, monthly adjusted close",
                "assets": tickers, "tickers": tickers, "sector_names": names,
                "window": {"in_sample": [months[a], months[b - 1]],
                           "out_of_sample": [months[b], months[c - 1]]},
                "quirks": quirks, "stats": stats}
        inst = build_instance(R_in, R_out, sectors, K, q, cfg["sector_cap"], meta, X)
        if inst is not None:
            return inst
    raise RuntimeError(f"Could not generate {name}")


def generate_level(level, months, tickers_all, R_all):
    cfg = LEVELS[level]
    insts, splits = [], {s: [] for s in cfg["splits"]}
    for n in cfg["sizes"]:
        idx = 0
        for split, count in cfg["splits"].items():
            for j in range(count):
                name = f"y{level[0]}{n:02d}_{split}_{j:02d}"
                inst = generate_instance(name, level, n, split, SEED[level] * 1000 + 100 * n + idx,
                                         months, tickers_all, R_all)
                insts.append(inst)
                splits[split].append(name)
                idx += 1
    return {
        "description": "Budget-constrained portfolio selection on real monthly returns "
                       "(Yahoo Finance). min q*x^T Sigma x - mu^T x  s.t. sum(x)=K. "
                       "Bitstrings: character i = asset i (NOT Qiskit little-endian). "
                       "See quantum/portfolio_data_yfinance.py.",
        "level": level,
        "prices_file": str(PRICES_CSV.relative_to(DATA_DIR.parent)),
        "months": [months[0], months[-1]],
        "splits": splits,
        "instances": insts,
    }


def make_instance(tickers, in_start, in_end, K, q, name="custom", sector_cap=False):
    """Build one verified instance from hand-picked tickers and dates ("YYYY-MM").

    mu/Sigma are estimated on [in_start, in_end]; the following 24 months (or
    as many as the CSV has) are stored as out-of-sample returns. Arrays are
    numpy, like ``load_split``. Raises ValueError if the instance is rejected
    (exact tie, non-PD Sigma, or a penalty threshold ~0: try another q or K).
    """
    months, tickers_all, R_all = load_returns()
    unknown = [t for t in tickers if t not in tickers_all or t == MARKET]
    if unknown:
        raise ValueError(f"Not in the cached universe: {unknown}")
    a, b = months.index(in_start), months.index(in_end) + 1
    c = min(b + T_OUT, len(months))
    cols = [tickers_all.index(t) for t in tickers]
    R = R_all[:, cols]
    names = list(dict.fromkeys(SECTOR_OF[t] for t in tickers))
    quirks, stats = _quirks(R[a:b], list(tickers), R_all[a:b, tickers_all.index(MARKET)])
    meta = {"name": name, "level": "custom", "split": None,
            "source": "Yahoo Finance via yfinance, monthly adjusted close",
            "assets": list(tickers), "tickers": list(tickers), "sector_names": names,
            "window": {"in_sample": [months[a], months[b - 1]],
                       "out_of_sample": [months[b], months[c - 1]] if c > b else None},
            "quirks": quirks, "stats": stats}
    inst = build_instance(R[a:b], R[b:c], [names.index(SECTOR_OF[t]) for t in tickers],
                              K, q, sector_cap, meta)
    if inst is None:
        raise ValueError("Instance rejected (tie, non-PD Sigma or ~0 penalty threshold)")
    inst = json.loads(json.dumps(inst))  # same types as a loaded instance
    for k in ("mu", "sigma", "returns_in_sample", "returns_out_of_sample", "sectors"):
        inst[k] = np.array(inst[k])
    return inst


def load_split(level="beginner", split=None):
    """{name: instance} with numpy arrays; ``split`` in train/val/test or None."""
    return _load(PATHS[level], split)


def _load(path, split=None):
    """{name: instance} with mu/sigma (and return histories) as numpy arrays.

    ``split``: "train", "val", "test" or None for all.
    """
    data = json.loads(Path(path).read_text())
    out = {}
    for inst in data["instances"]:
        if split is not None and inst["split"] != split:
            continue
        inst = dict(inst)
        for k in ("mu", "sigma", "returns_in_sample", "returns_out_of_sample"):
            inst[k] = np.array(inst[k])
        inst["sectors"] = np.array(inst["sectors"])
        out[inst["name"]] = inst
    return out


def as_sector_instance(inst):
    """View of an intermediate instance whose optimum/worst are the sector-constrained
    ones, so ``approximation_ratio`` and ``sample_metrics`` score against them.
    (Validity in ``sample_metrics`` still only checks the budget: also check the caps.)"""
    sc = inst["sector_constrained"]
    out = dict(inst)
    out.update({k: v for k, v in sc.items()})
    out["penalty_threshold"] = None
    return out


def verify(inst):
    """Recompute ground truth from the stored, rounded mu/sigma and assert it matches."""
    verify_budget_only(inst)  # optimum + exact penalty threshold, as for the beginner set
    mu, sigma, q, K, n = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"], inst["n_assets"]
    X = _all_bits(n)
    f = _all_objectives(X, mu, sigma, q)
    gt = _solve(mu, sigma, q, K, X, f)
    assert gt.pop("_abs_gap") >= TIE_TOL
    assert gt["worst_feasible_value"] == inst["worst_feasible_value"]
    assert gt["classical_baselines"] == inst["classical_baselines"]
    for b in gt["classical_baselines"].values():
        assert b["ratio"] <= 1 + 1e-9 and len(b["selected"]) == K
    if "sector_constrained" in inst:
        sc = inst["sector_constrained"]
        sectors = np.asarray(inst["sectors"])
        g2 = _solve(mu, sigma, q, K, X, f, sectors, sc["max_per_sector"])
        assert g2.pop("_abs_gap") >= TIE_TOL
        assert g2["optimal"] == sc["optimal"]
        assert sc["optimal"]["selected"] != inst["optimal"]["selected"]  # the cap binds
        sel = sc["optimal"]["selected"]
        assert np.bincount(sectors[sel]).max() <= sc["max_per_sector"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--download", action="store_true", help="re-download prices from Yahoo")
    args = ap.parse_args(argv)
    if args.download or not PRICES_CSV.exists():
        download_prices()
    months, tickers_all, R_all = load_returns()
    print(f"Returns {months[0]} .. {months[-1]} ({len(months)} months, {len(tickers_all)} tickers)")
    for level, path in PATHS.items():
        data = generate_level(level, months, tickers_all, R_all)
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"\n== {level}: {path.relative_to(DATA_DIR.parent)} ({path.stat().st_size / 1e3:.0f} kB)")
        print(f"{'name':>17} {'K':>2} {'q':>6} {'in-sample':>17} {'gap':>7} {'#r>.95':>6} "
              f"{'cond':>7} {'lam/rng':>7} {'LS':>3}  optimum")
        for inst in load_split(level).values():
            verify(inst)
            d = inst["difficulty"]
            ls = "greedy_local_search" in d["baselines_hitting_optimum"]
            opt = ",".join(inst["tickers"][i] for i in inst["optimal"]["selected"])
            w = inst["window"]["in_sample"]
            print(f"{inst['name']:>17} {inst['budget']:>2} {inst['risk_factor']:>6.3f} "
                  f"{w[0]}..{w[1]} {d['relative_gap']:>7.4f} {d['num_near_optimal']:>6} "
                  f"{d['sigma_condition_number']:>7.0f} {d['lambda_over_range']:>7.3f} "
                  f"{'yes' if ls else 'no':>3}  {opt}")
        print(f"Wrote and verified {len(data['instances'])} instances.")


if __name__ == "__main__":
    main()
