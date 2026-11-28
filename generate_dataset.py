"""Generate a fictional 10-stock dataset for quantum portfolio optimization.

Uses a linear factor model so the covariance matrix is positive semi-definite
by construction:  Sigma = B @ F @ B.T + diag(idiosyncratic_var)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

# ---------------------------------------------------------------------------
# Stock universe — all fictional
# ---------------------------------------------------------------------------
# (ticker, company, sector, expected_return, volatility)
STOCKS = [
    ("AURX", "Auronix Dynamics",      "Aerospace & Defense",  0.142, 0.28),
    ("BORE", "Boreal Energy",         "Renewable Energy",     0.118, 0.32),
    ("CRYN", "Cryon Semiconductor",   "Technology",           0.165, 0.35),
    ("DLTH", "Delta Health Systems",  "Healthcare",           0.092, 0.18),
    ("EMBR", "Ember Financial Group", "Financials",           0.105, 0.22),
    ("FLUX", "Fluxion Robotics",      "Industrials",          0.155, 0.33),
    ("GRNT", "Granite Materials",     "Materials",            0.078, 0.22),
    ("HELS", "Helios Cloud Systems",  "Technology",           0.148, 0.32),
    ("IVRY", "Ivory Consumer Brands", "Consumer Staples",     0.065, 0.14),
    ("JETS", "Jetstream Logistics",   "Industrials",          0.088, 0.24),
]

# ---------------------------------------------------------------------------
# Factor model: market / growth / energy
# ---------------------------------------------------------------------------
# Factor covariance F (3x3), symmetric positive definite
FACTORS = ["market", "growth", "energy"]
FACTOR_COV = [
    [0.0400, 0.0240, 0.0140],
    [0.0240, 0.0625, 0.0080],
    [0.0140, 0.0080, 0.0529],
]

# Loadings B (10x3): [market, growth, energy]
# Market loadings all positive; growth tilts toward tech; energy toward BORE/GRNT.
LOADINGS = {
    "AURX": [0.72, 0.35, 0.10],
    "BORE": [0.65, 0.15, 0.85],
    "CRYN": [0.80, 0.85, 0.05],
    "DLTH": [0.55, -0.15, 0.05],
    "EMBR": [0.78, 0.20, 0.10],
    "FLUX": [0.74, 0.80, 0.15],
    "GRNT": [0.60, -0.05, 0.50],
    "HELS": [0.76, 0.70, 0.05],
    "IVRY": [0.48, -0.35, 0.10],
    "JETS": [0.70, 0.10, 0.45],
}


# ---------------------------------------------------------------------------
# Small linear-algebra helpers (stdlib only)
# ---------------------------------------------------------------------------
def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    n, k, m = len(a), len(b), len(b[0])
    return [
        [sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)]
        for i in range(n)
    ]


def transpose(a: list[list[float]]) -> list[list[float]]:
    return [list(row) for row in zip(*a)]


def cholesky(a: list[list[float]]) -> list[list[float]] | None:
    """Lower-triangular L with L @ L.T = a, or None if not PSD."""
    n = len(a)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                d = a[i][i] - s
                if d <= 0.0:
                    return None
                L[i][j] = math.sqrt(d)
            else:
                L[i][j] = (a[i][j] - s) / L[j][j]
    return L


# ---------------------------------------------------------------------------
# Build covariance matrix
# ---------------------------------------------------------------------------
tickers = [s[0] for s in STOCKS]
n = len(STOCKS)

B = [LOADINGS[t] for t in tickers]
BF = matmul(B, FACTOR_COV)
cov = matmul(BF, transpose(B))

# Add idiosyncratic variance so that sqrt(diag(cov)) matches target volatility.
for i, (_, _, _, _, vol) in enumerate(STOCKS):
    systematic = cov[i][i]
    target_var = vol * vol
    idio = target_var - systematic
    if idio <= 0:
        raise ValueError(
            f"{tickers[i]}: systematic variance {systematic:.4f} "
            f"exceeds target {target_var:.4f}"
        )
    cov[i][i] = target_var
    # stash idio for metadata below
    STOCKS[i] = STOCKS[i] + (idio,)  # type: ignore[assignment]

# Symmetrize to kill floating-point drift
for i in range(n):
    for j in range(i + 1, n):
        v = 0.5 * (cov[i][j] + cov[j][i])
        cov[i][j] = cov[j][i] = v

if cholesky(cov) is None:
    raise RuntimeError("covariance matrix is not positive semi-definite")

# Correlation matrix
std = [math.sqrt(cov[i][i]) for i in range(n)]
corr = [
    [cov[i][j] / (std[i] * std[j]) for j in range(n)]
    for i in range(n)
]

# ---------------------------------------------------------------------------
# Package output
# ---------------------------------------------------------------------------
def r3(x: float) -> float:
    return round(x, 6)


dataset = {
    "metadata": {
        "title": "Fictional stock universe for quantum portfolio optimization",
        "n_assets": n,
        "return_horizon": "annualized",
        "risk_definition": "annualized standard deviation of returns",
        "covariance_model": "linear factor model: Sigma = B F B^T + D",
        "factors": FACTORS,
        "factor_covariance": [[r3(v) for v in row] for row in FACTOR_COV],
        "note": "All companies, tickers, and figures are fictional.",
    },
    "stocks": [
        {
            "ticker": t,
            "company": c,
            "sector": s,
            "expected_return": r3(mu),
            "risk": r3(vol),
            "idiosyncratic_vol": r3(math.sqrt(idio)),
            "factor_loadings": {
                FACTORS[k]: r3(LOADINGS[t][k]) for k in range(len(FACTORS))
            },
        }
        for (t, c, s, mu, vol, idio) in STOCKS  # type: ignore[misc]
    ],
    "expected_returns": [r3(s[3]) for s in STOCKS],  # type: ignore[index]
    "risks": [r3(s[4]) for s in STOCKS],  # type: ignore[index]
    "covariance_matrix": [[r3(v) for v in row] for row in cov],
    "correlation_matrix": [[r3(v) for v in row] for row in corr],
}

out = Path(__file__).parent / "data" / "stocks.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dataset, indent=2) + "\n")

# Console summary
print(f"Wrote {out}")
print(f"\n{'Ticker':<6} {'Company':<24} {'Sector':<22} {'E[r]':>7} {'Risk':>7}")
print("-" * 70)
for s in dataset["stocks"]:
    print(
        f"{s['ticker']:<6} {s['company']:<24} {s['sector']:<22} "
        f"{s['expected_return']:>7.3f} {s['risk']:>7.3f}"
    )

print("\nCorrelation matrix (off-diagonal range: "
      f"{min(corr[i][j] for i in range(n) for j in range(n) if i != j):.3f} .. "
      f"{max(corr[i][j] for i in range(n) for j in range(n) if i != j):.3f})")
print("Cholesky check: covariance is positive definite.")
