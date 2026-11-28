"""Simulate multi-year stock growth and portfolio performance.

Reads data/stocks.json, simulates correlated geometric-Brownian-motion price
paths, and writes web/src/data/simulation.json for the visualization app.

Portfolios (all equal-weighted for now):
  - qaoa     : QAOA                 -> 5 stocks drawn at random
  - classical: Mean-Variance        -> 5 stocks drawn at random
  - user     : User Selection       -> 5 stocks drawn at random
  - market   : Total Market         -> all 10 stocks
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).parent
STOCKS_PATH = ROOT / "data" / "stocks.json"
OUT_PATH = ROOT / "web" / "src" / "data" / "simulation.json"

YEARS = 5
STEPS_PER_YEAR = 12          # monthly
N_STEPS = YEARS * STEPS_PER_YEAR
DT = 1.0 / STEPS_PER_YEAR
SEED = 42
N_PICK = 5


# ---------------------------------------------------------------------------
# Linear algebra (stdlib)
# ---------------------------------------------------------------------------
def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n, k, m = len(a), len(b), len(b[0])
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)]
        for i in range(n)
    ]


def cholesky(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                d = a[i][i] - s
                if d <= 0.0:
                    raise ValueError("matrix not positive definite")
                L[i][j] = math.sqrt(d)
            else:
                L[i][j] = (a[i][j] - s) / L[j][j]
    return L


# ---------------------------------------------------------------------------
# Load universe
# ---------------------------------------------------------------------------
stocks = json.loads(STOCKS_PATH.read_text())
tickers: list[str] = [s["ticker"] for s in stocks["stocks"]]
mu: list[float] = stocks["expected_returns"]
cov: list[list[float]] = stocks["covariance_matrix"]
n = len(tickers)

L = cholesky(cov)

# ---------------------------------------------------------------------------
# Correlated GBM price paths
# ---------------------------------------------------------------------------
rng = random.Random(SEED)

# prices[t][i] = price of asset i at time t (t = 0 .. N_STEPS)
prices: list[list[float]] = [[100.0] * n]

drift = [(mu[i] - 0.5 * cov[i][i]) * DT for i in range(n)]
scale = math.sqrt(DT)

for _ in range(N_STEPS):
    z = [rng.gauss(0.0, 1.0) for _ in range(n)]
    # correlated shock: eps = L @ z
    eps = [sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(n)]
    prev = prices[-1]
    nxt = [
        prev[i] * math.exp(drift[i] + scale * eps[i])
        for i in range(n)
    ]
    prices.append(nxt)

# ---------------------------------------------------------------------------
# Timeline labels (monthly, starting next month)
# ---------------------------------------------------------------------------
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
start_year = 2025
start_month = 0
timeline = ["Start"]
for t in range(1, N_STEPS + 1):
    idx = start_month + t - 1
    year = start_year + idx // 12
    timeline.append(f"{months[idx % 12]} {year}")

# ---------------------------------------------------------------------------
# Portfolio construction
# ---------------------------------------------------------------------------
def portfolio_value(selected: list[str]) -> list[float]:
    idx = [tickers.index(t) for t in selected]
    w = 1.0 / len(idx)
    return [
        round(100.0 * sum(w * prices[t][i] / prices[0][i] for i in idx), 4)
        for t in range(N_STEPS + 1)
    ]


def pick_five(seed_offset: int) -> list[str]:
    return random.Random(SEED + seed_offset).sample(tickers, N_PICK)

# Independent random selections — overlap between algorithms is expected.
selections = {
    "qaoa": pick_five(10),
    "classical": pick_five(20),
    "user": pick_five(30),
    "market": tickers[:],
}

PORTFOLIO_META = [
    {
        "id": "qaoa",
        "name": "QAOA",
        "description": "Quantum Approximate Optimization Algorithm",
        "color": "#7c6cf0",
    },
    {
        "id": "classical",
        "name": "Mean-Variance",
        "description": "Classical Markowitz-style optimizer",
        "color": "#2dd4bf",
    },
    {
        "id": "user",
        "name": "User Selection",
        "description": "Manual / discretionary stock picks",
        "color": "#fbbf24",
    },
    {
        "id": "market",
        "name": "Total Market",
        "description": "Equal-weighted basket of every stock",
        "color": "#94a3b8",
    },
]

portfolios = []
for meta in PORTFOLIO_META:
    sel = selections[meta["id"]]
    portfolios.append({
        **meta,
        "tickers": sel,
        "n_assets": len(sel),
        "values": portfolio_value(sel),
    })

# Per-stock normalized growth (base 100) for the secondary chart
stock_series = {
    t: [round(100.0 * prices[k][i] / prices[0][i], 4) for k in range(N_STEPS + 1)]
    for i, t in enumerate(tickers)
}

# Correlation summaries for the stock-picker cards
corr_matrix = stocks["correlation_matrix"]
corr_summary = {}
for i, t in enumerate(tickers):
    pairs = sorted(
        [(tickers[j], corr_matrix[i][j]) for j in range(n) if j != i],
        key=lambda x: x[1],
    )
    corr_summary[t] = {
        "avg": round(sum(c for _, c in pairs) / len(pairs), 3),
        "min_ticker": pairs[0][0],
        "min_corr": round(pairs[0][1], 3),
        "max_ticker": pairs[-1][0],
        "max_corr": round(pairs[-1][1], 3),
    }

# Final summary for the UI
summary = {
    p["id"]: {
        "final_value": p["values"][-1],
        "total_return_pct": round(p["values"][-1] - 100.0, 2),
        "best_stock": max(sel := p["tickers"],
                          key=lambda t: stock_series[t][-1]),
        "worst_stock": min(sel, key=lambda t: stock_series[t][-1]),
    }
    for p in portfolios
}

simulation = {
    "metadata": {
        "title": "Simulated portfolio growth",
        "years": YEARS,
        "steps_per_year": STEPS_PER_YEAR,
        "n_steps": N_STEPS,
        "seed": SEED,
        "model": "correlated geometric Brownian motion",
        "base_value": 100.0,
        "weighting": "equal-weighted within each portfolio",
        "selection_note": (
            "QAOA / Mean-Variance / User currently pick 5 stocks at random; "
            "these are placeholders until real optimizers are wired in."
        ),
    },
    "timeline": timeline,
    "tickers": tickers,
    "stock_prices": {
        t: [round(prices[k][i], 4) for k in range(N_STEPS + 1)]
        for i, t in enumerate(tickers)
    },
    "stock_series": stock_series,
    "stocks": stocks["stocks"],
    "correlation_matrix": corr_matrix,
    "correlation_summary": corr_summary,
    "portfolios": portfolios,
    "summary": summary,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(simulation, indent=2) + "\n")

print(f"Wrote {OUT_PATH}")
print(f"Timeline: {timeline[0]} .. {timeline[-1]} ({len(timeline)} points)")
print(f"\n{'Portfolio':<16} {'Assets':>6} {'Final':>9} {'Return':>9}  Picked")
print("-" * 80)
for p in portfolios:
    ret = summary[p["id"]]["total_return_pct"]
    picks = ", ".join(p["tickers"]) if p["id"] != "market" else "(all)"
    print(f"{p['name']:<16} {p['n_assets']:>6} {p['values'][-1]:>9.2f} {ret:>+8.2f}%  {picks}")
