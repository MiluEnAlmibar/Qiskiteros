"""Classical baselines for the Intermediate level, all on the same FeasibleSpace.

Every method reports how many evaluations of f(x) it used, so it can be compared
with the shot budget of the quantum generator (one shot = one evaluated portfolio).

* ``exhaustive``      exact optimum, C(n, K) evaluations.
* ``greedy``          add the asset that most lowers f, K times (~ n K evaluations).
* ``markowitz_relaxation``  classical Markowitz: solve the convex problem with
  0 <= x_i <= 1 instead of x_i in {0, 1}, then keep the K largest weights.
* ``local_search``    from any portfolio, apply the best swap (one asset out, one
  in) while it improves f: a cheap way to repair the two heuristics above.
* ``simulated_annealing``  swap moves (one asset out, one in): stays feasible.
* ``train_pl_policy`` classical *generative ML* counterpart of the quantum model:
  a Plackett-Luce policy (draw K assets without replacement with softmax(w)),
  trained with REINFORCE on the same annealed-CVaR objective and the same samples
  per iteration. Unlike a Born machine its log-likelihood is tractable, so it can
  use the score-function gradient from the very samples it draws.
"""

from __future__ import annotations

import numpy as np

from quantum.portfolio_data import approximation_ratio, greedy_selection, objective
from quantum.portfolio_qml import alpha_schedule, distribution_metrics


def _f(x, inst):
    return objective(x, inst["mu"], inst["sigma"], inst["risk_factor"])


def exhaustive(space):
    return {"x": space.X[space.iopt], "value": float(space.f[space.iopt]), "evals": space.d}


def greedy(inst):
    n, K = inst["n_assets"], inst["budget"]
    sel = greedy_selection(inst["mu"], inst["sigma"], inst["risk_factor"], K)
    x = np.zeros(n, dtype=int)
    x[sel] = 1
    return {"x": x, "value": _f(x, inst), "evals": sum(n - k for k in range(K))}


def markowitz_relaxation(inst):
    """Continuous Markowitz (convex QP: Sigma is positive definite) + rounding to top-K."""
    from scipy.optimize import minimize

    mu, S, q, K = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"]
    n = len(mu)
    res = minimize(lambda w: q * w @ S @ w - mu @ w, np.full(n, K / n),
                   jac=lambda w: 2 * q * S @ w - mu, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - K,
                                 "jac": lambda w: np.ones(n)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    x = np.zeros(n, dtype=int)
    x[np.argsort(-res.x)[:K]] = 1
    return {"x": x, "value": _f(x, inst), "weights": res.x, "relaxed_value": float(res.fun),
            "evals": 1}


def local_search(inst, x0):
    """Best-improvement swap descent until no swap improves f (a local optimum)."""
    x = np.array(x0, dtype=int)
    v, evals = _f(x, inst), 0
    while True:
        best = (v, None)
        for i in np.flatnonzero(x == 1):
            for j in np.flatnonzero(x == 0):
                x[i], x[j] = 0, 1
                nv = _f(x, inst)
                evals += 1
                if nv < best[0] - 1e-15:
                    best = (nv, (i, j))
                x[i], x[j] = 1, 0
        if best[1] is None:
            return {"x": x, "value": float(v), "evals": evals}
        i, j = best[1]
        x[i], x[j] = 0, 1
        v = best[0]


def simulated_annealing(inst, steps=2000, t0=None, t1=None, seed=0, x0=None):
    """Metropolis with swap moves and geometric cooling. Returns best + trace."""
    rng = np.random.default_rng(seed)
    n, K = inst["n_assets"], inst["budget"]
    if x0 is None:
        x = np.zeros(n, dtype=int)
        x[rng.choice(n, K, replace=False)] = 1
    else:
        x = np.array(x0, dtype=int)
    v = _f(x, inst)
    # Temperature scale from the spread of f over 20 random portfolios (no brute-force
    # information); those evaluations are counted.
    probe = []
    for _ in range(20):
        y = np.zeros(n)
        y[rng.choice(n, K, replace=False)] = 1
        probe.append(_f(y, inst))
    scale = float(np.std(probe))
    t0 = 0.5 * scale if t0 is None else t0
    t1 = 5e-3 * scale if t1 is None else t1
    best_x, best_v = x.copy(), v
    trace = [(21, approximation_ratio(best_v, inst))]
    for k in range(steps):
        T = t0 * (t1 / t0) ** (k / max(steps - 1, 1))
        i = rng.choice(np.flatnonzero(x == 1))
        j = rng.choice(np.flatnonzero(x == 0))
        x[i], x[j] = 0, 1
        nv = _f(x, inst)
        if nv <= v or rng.random() < np.exp(-(nv - v) / T):
            v = nv
            if v < best_v:
                best_x, best_v = x.copy(), v
        else:
            x[i], x[j] = 1, 0
        trace.append((k + 22, approximation_ratio(best_v, inst)))
    return {"x": best_x, "value": float(best_v), "evals": steps + 21, "trace": np.array(trace)}


# --------------------------------------------------------------------------- #
# Plackett-Luce generative policy
# --------------------------------------------------------------------------- #
def pl_sample(w, K, batch, rng):
    """Ordered draws without replacement (Gumbel-top-K) -> (batch, K) asset indices."""
    g = w - np.log(-np.log(rng.random((batch, len(w)))))
    return np.argsort(-g, axis=1)[:, :K]


def pl_grad_logp(w, seq):
    """d log P(ordered seq) / d w for every row of ``seq``."""
    B, K = seq.shape
    grad = np.zeros((B, len(w)))
    alive = np.ones((B, len(w)), dtype=bool)
    rows = np.arange(B)
    for t in range(K):
        e = np.where(alive, np.exp(w - w.max()), 0.0)
        grad -= e / e.sum(axis=1, keepdims=True)
        grad[rows, seq[:, t]] += 1.0
        alive[rows, seq[:, t]] = False
    return grad


def pl_distribution(w, space):
    """Exact probability of every feasible set (sum over the K! draw orders, by DP)."""
    ew = np.exp(w - w.max())
    Z = ew.sum()
    idx = np.array([np.flatnonzero(r) for r in space.X])  # (d, K)
    e_in = ew[idx]
    K = space.K
    dp = np.zeros((space.d, 2**K))
    dp[:, 0] = 1.0
    for T in range(2**K):
        if not dp[:, T].any():
            continue
        used = sum(e_in[:, j] for j in range(K) if T >> j & 1) if T else 0.0
        for j in range(K):
            if not T >> j & 1:
                dp[:, T | 1 << j] += dp[:, T] * e_in[:, j] / (Z - used)
    p = dp[:, -1]
    return p / p.sum()


def train_pl_policy(space, iters=300, batch=256, alpha=(0.01, 1.0), lr=0.1, seed=0,
                    log_every=10):
    """REINFORCE on CVaR_alpha with the elite (best alpha fraction) of each batch."""
    rng = np.random.default_rng(seed)
    inst, n, K = space.inst, space.n, space.K
    w = np.zeros(n)
    m, v = np.zeros(n), np.zeros(n)
    pw = 1 << np.arange(n, dtype=np.int64)
    evals, seen_best, first_hit, hist = 0, np.inf, None, []
    for t in range(1, iters + 1):
        a = alpha_schedule(alpha, t - 1, iters)
        seq = pl_sample(w, K, batch, rng)
        rows = np.searchsorted(space.masks, (pw[seq]).sum(axis=1))
        cost = space.f[rows]
        evals += batch
        if first_hit is None and (rows == space.iopt).any():
            first_hit = evals
        seen_best = min(seen_best, cost.min())
        k = max(1, int(np.ceil(a * batch)))
        elite = np.argsort(cost)[:k]
        var = cost[elite[-1]]
        g = ((cost[elite] - var)[:, None] * pl_grad_logp(w, seq[elite])).sum(axis=0) / k
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if t % log_every == 0 or t == 1:
            hist.append({"step": t, "evals": evals,
                         "best_seen_ratio": float(approximation_ratio(seen_best, inst)),
                         **distribution_metrics(pl_distribution(w, space), space)})
    return {"w": w, "history": hist, "evals": evals, "first_hit": first_hit}
