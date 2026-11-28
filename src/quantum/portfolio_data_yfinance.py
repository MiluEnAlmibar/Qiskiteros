"""Portfolio instances built from REAL monthly prices (Yahoo Finance via yfinance).

Same problem, schema, rejection rules and ground truth as
``quantum.portfolio_data_realistic`` (it reuses ``build_instance``), but the
return histories are real instead of simulated. So the "quirks" are real too:
GOOG/GOOGL are almost the same asset, V/MA and KO/PEP are highly correlated,
GLD and TLT behave as hedges, TSLA/NVDA are high-volatility outliers, and some
windows include the 2020 crash or the 2022 drawdown.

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

Extra fields on top of the realistic schema: ``tickers`` (= ``assets``),
``sector_names``, ``window`` (dates of in/out-of-sample) and ``stats``
(annualised return/vol per asset, beta to SPY). ``quirks`` is detected from
the in-sample data: twin (corr > 0.9), hedge (beta to SPY < 0.2), lottery
(vol > 2x the median of the instance), negative_mean.

Usage:
    uv run python -m quantum.portfolio_data_yfinance --download   # fetch prices + build
    uv run python -m quantum.portfolio_data_yfinance              # build from cached CSV
    from quantum.portfolio_data_yfinance import load_split
    train = load_split("beginner", "train")
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from quantum import portfolio_data_realistic as pdr

DATA_DIR = pdr.DATA_DIR
PRICES_CSV = DATA_DIR / "raw" / "yfinance_monthly_close.csv"
PATHS = {
    "beginner": DATA_DIR / "portfolio_yfinance_beginner.json",
    "intermediate": DATA_DIR / "portfolio_yfinance_intermediate.json",
}
START = "2011-12-01"  # first return = Jan 2012
MARKET = "SPY"        # market proxy for betas; not part of the investable universe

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
    T = pdr.T_OUT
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
    cfg = pdr.LEVELS[level]
    rng = np.random.default_rng(seed)
    X = pdr._all_bits(n)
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
        inst = pdr.build_instance(R_in, R_out, sectors, K, q, cfg["sector_cap"], meta, X)
        if inst is not None:
            return inst
    raise RuntimeError(f"Could not generate {name}")


def generate_level(level, months, tickers_all, R_all):
    cfg = pdr.LEVELS[level]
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
    c = min(b + pdr.T_OUT, len(months))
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
    inst = pdr.build_instance(R[a:b], R[b:c], [names.index(SECTOR_OF[t]) for t in tickers],
                              K, q, sector_cap, meta)
    if inst is None:
        raise ValueError("Instance rejected (tie, non-PD Sigma or ~0 penalty threshold)")
    inst = json.loads(json.dumps(inst))  # same types as a loaded instance
    for k in ("mu", "sigma", "returns_in_sample", "returns_out_of_sample", "sectors"):
        inst[k] = np.array(inst[k])
    return inst


def load_split(level="beginner", split=None):
    """{name: instance} with numpy arrays; ``split`` in train/val/test or None."""
    return pdr.load_split(level, split, path=PATHS[level])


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
            pdr.verify(inst)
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
