"""Intermediate level: constraint-preserving QAOA vs penalty QAOA vs classical baselines.

Methods (all simulated exactly, i.e. infinite shots, no hardware noise):

A. ``run_penalty``  standard QAOA (X mixer) with the penalty lam * (sum(x) - K)^2.
                    This is the beginner solution.
B. ``run_xy``       Dicke initial state + complete-graph XY mixer. Every state it
                    produces has exactly K assets, so no penalty (and no lam) is needed.
C. ``run_warm``     warm-start QAOA (Egger, Marecek & Woerner, Quantum 5, 479, 2021):
                    the initial state encodes the continuous relaxation and the mixer is
                    rotated to match it. Uses the penalty, like A.
D. ``xy_state``     with fixed angles: angles of B learned on training instances and
                    reused on new instances without optimising (parameter transfer).
E. ``warm=True``    B / D started from the continuous relaxation projected onto the
                    feasible portfolios (``Problem.warm_init``) instead of the Dicke state:
                    warm start AND 100 % feasible samples.

Why B scales. Restricted to the C(n, K) feasible portfolios, the complete-graph XY
mixer sum_{i<j} (X_i X_j + Y_i Y_j) / 2 is the adjacency matrix of the Johnson graph
J(n, K): two portfolios are connected iff they differ by swapping one asset for
another. That matrix has only min(K, n - K) + 1 distinct eigenvalues
(K - t)(n - K - t) - t, t = 0..min(K, n - K). Hence the Krylov space of any vector has
at most that dimension and ``krylov_expm`` computes e^{-i beta M} psi EXACTLY with
<= 9 sparse matrix-vector products for n = 16, K = 8 (12 870 portfolios), with no
dense matrices.

Cost normalisation. B and D use f standardised over the uniform distribution on
feasible portfolios (mean 0, std 1). The shift is a global phase; the scaling makes
gamma dimensionless, so angles are comparable (and transferable) across instances.
The std could be estimated by sampling random feasible portfolios, so this does not
need the brute-force enumeration.

Bit order: asset i <-> bit i of the basis index (as in ``portfolio_qaoa`` and Qiskit).
Angles: [gamma_1..gamma_p, beta_1..beta_p].
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from quantum.portfolio_data import approximation_ratio
from quantum.portfolio_qaoa import energies, qaoa_state


# --------------------------------------------------------------------------- #
# Feasible subspace
# --------------------------------------------------------------------------- #
DENSE_MAX = 1500   # below this many feasible portfolios, diagonalise the mixer once


class Problem:
    """Feasible portfolios of an instance, their objective and approximation ratio."""

    def __init__(self, inst):
        n, K = inst["n_assets"], inst["budget"]
        self.inst, self.n, self.K = inst, n, K
        self.masks = np.array(sorted(sum(1 << i for i in c) for c in combinations(range(n), K)),
                              dtype=np.int64)
        self.d = len(self.masks)
        self.X = ((self.masks[:, None] >> np.arange(n)) & 1).astype(float)
        mu, S, q = inst["mu"], inst["sigma"], inst["risk_factor"]
        self.f = q * np.einsum("bi,ij,bj->b", self.X, S, self.X) - self.X @ mu
        self.r = approximation_ratio(self.f, inst)
        self.fn = (self.f - self.f.mean()) / self.f.std()
        opt_mask = sum(1 << i for i in inst["optimal"]["selected"])
        self.iopt = int(np.searchsorted(self.masks, opt_mask))
        assert self.masks[self.iopt] == opt_mask
        assert np.isclose(self.r[self.iopt], 1.0, atol=1e-6) and self.r.max() <= 1 + 1e-6
        self._M = None
        self._eig = None

    def mix(self, psi, beta):
        """e^{-i beta M} psi: cached dense eigendecomposition when small, exact Krylov otherwise."""
        if self.d <= DENSE_MAX:
            if self._eig is None:
                self._eig = np.linalg.eigh(self.M.toarray())
            w, V = self._eig
            return V @ (np.exp(-1j * beta * w) * (V.T @ psi))
        return krylov_expm(self.M, psi, beta, self.n_eigs)

    @property
    def M(self):
        """Complete-graph XY mixer in the feasible basis (Johnson graph adjacency)."""
        if self._M is None:
            rows, cols = [], []
            for i in range(self.n):
                for j in range(self.n):
                    if i == j:
                        continue
                    src = np.flatnonzero(((self.masks >> i) & 1 == 1) & ((self.masks >> j) & 1 == 0))
                    rows.append(src)
                    cols.append(np.searchsorted(self.masks, self.masks[src] ^ ((1 << i) | (1 << j))))
            rows, cols = np.concatenate(rows), np.concatenate(cols)
            self._M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.d, self.d))
        return self._M

    def warm_init(self, eps=0.25):
        """Warm start inside the feasible subspace: the product state prod_i Ry(t_i)|0> of
        method C projected onto the weight-K portfolios and renormalised, i.e. amplitude of
        portfolio x  ~  sqrt(prod_i c_i^x_i (1 - c_i)^(1 - x_i)), c = relaxation clipped to [eps, 1-eps]."""
        c = np.clip(np.asarray(self.inst["relaxation"]["x"], float), eps, 1 - eps)
        logw = self.X @ np.log(c) + (1 - self.X) @ np.log(1 - c)
        amp = np.exp(0.5 * (logw - logw.max()))
        return amp / np.linalg.norm(amp)

    @property
    def n_eigs(self):
        return min(self.K, self.n - self.K) + 1

    def johnson_eigenvalues(self):
        n, K = self.n, self.K
        return np.array([(K - t) * (n - K - t) - t for t in range(self.n_eigs)], dtype=float)


def krylov_expm(M, psi, beta, m):
    """e^{-i beta M} psi for Hermitian M with at most m distinct eigenvalues (exact).

    Lanczos with full re-orthogonalisation; the Krylov space closes after <= m steps.
    """
    nrm = np.linalg.norm(psi)
    V = np.zeros((m, len(psi)), dtype=complex)
    a, b = np.zeros(m), np.zeros(m)
    V[0] = psi / nrm
    k_used = m
    for k in range(m):
        w = M @ V[k]
        a[k] = np.vdot(V[k], w).real
        for _ in range(2):
            w -= V[:k + 1].T @ (V[:k + 1].conj() @ w)
        if k + 1 == m:
            break
        b[k] = np.linalg.norm(w)
        if b[k] < 1e-10:
            k_used = k + 1
            break
        V[k + 1] = w / b[k]
    T = np.diag(a[:k_used]) + np.diag(b[:k_used - 1], 1) + np.diag(b[:k_used - 1], -1)
    w_, U = np.linalg.eigh(T)
    return nrm * (V[:k_used].T @ (U @ (np.exp(-1j * beta * w_) * U[0])))


# --------------------------------------------------------------------------- #
# States
# --------------------------------------------------------------------------- #
def xy_state(P, theta, warm=False):
    """B / D (warm=False): Dicke state; E (warm=True): relaxation projected onto the feasible
    portfolios. Then p layers of [cost phase on standardised f, XY mixer]."""
    p = len(theta) // 2
    psi = P.warm_init().astype(complex) if warm else np.full(P.d, P.d ** -0.5, dtype=complex)
    for g, b in zip(theta[:p], theta[p:]):
        psi = P.mix(psi * np.exp(-1j * g * P.fn), b)
    return psi


def warm_angles(inst, eps=0.25):
    """Per-qubit Ry angles from the continuous relaxation, regularised to [eps, 1 - eps]."""
    c = np.clip(np.asarray(inst["relaxation"]["x"], float), eps, 1 - eps)
    return 2 * np.arcsin(np.sqrt(c))


def _apply_1q(psi, U, i, n):
    t = psi.reshape(2 ** (n - 1 - i), 2, 2 ** i)
    t0, t1 = t[:, 0, :].copy(), t[:, 1, :].copy()
    t[:, 0, :] = U[0, 0] * t0 + U[0, 1] * t1
    t[:, 1, :] = U[1, 0] * t0 + U[1, 1] * t1
    return t.reshape(-1)


def _ry(th):
    c, s = np.cos(th / 2), np.sin(th / 2)
    return np.array([[c, -s], [s, c]])


def warm_state(theta, E, n, angles):
    """C: prod_i Ry(t_i)|0>, then p layers of [cost phase, prod_i Ry(t_i) Rz(-2b) Ry(-t_i)]."""
    p = len(theta) // 2
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    amp = np.where(bits == 1, np.sin(angles / 2), np.cos(angles / 2)).prod(axis=1)
    psi = amp.astype(complex)
    for g, b in zip(theta[:p], theta[p:]):
        psi = psi * np.exp(-1j * g * E)
        rz = np.diag([np.exp(1j * b), np.exp(-1j * b)])
        for i in range(n):
            psi = _apply_1q(psi, _ry(angles[i]) @ rz @ _ry(-angles[i]), i, n)
    return psi


# --------------------------------------------------------------------------- #
# Optimisation (depth ladder: p starts from the optimum at p-1 plus an empty layer)
# --------------------------------------------------------------------------- #
class Runs(dict):
    """{p: result} plus ``nfev``: how many times the optimiser evaluated the energy
    (= circuit executions to estimate <H>), summed over all depths and starts."""
    nfev = 0


def _ladder(energy, ps, g_scale, n_starts, maxiter, seed):
    rng = np.random.default_rng(seed)
    out, prev, calls = Runs(), None, [0]

    def counted(th):
        calls[0] += 1
        return energy(th)

    for p in ps:
        if p == 0:
            th = np.array([])
        else:
            starts = []
            if prev is not None and len(prev) == 2 * (p - 1):
                starts.append(np.concatenate([prev[:p - 1], [0.0], prev[p - 1:], [0.0]]))
            while len(starts) < n_starts:
                starts.append(np.concatenate([rng.uniform(0, 2 * g_scale, p), rng.uniform(0, np.pi / 2, p)]))
            th = min((minimize(counted, s, method="COBYLA", options={"maxiter": maxiter}) for s in starts),
                     key=lambda z: z.fun).x
        out[p] = th
        prev = th
    out.nfev = calls[0]
    return out


def _with_probs(thetas, probs_fn):
    out = Runs({p: (th, probs_fn(th)) for p, th in thetas.items()})
    out.nfev = thetas.nfev
    return out


def run_xy(P, ps=range(0, 5), n_starts=3, maxiter=400, seed=0, warm=False):
    """B (or E with warm=True): optimise <f> over XY-QAOA angles on this instance.
    Returns {p: (theta, probs over feasible)} with ``.nfev``."""
    energy = lambda th: float(np.abs(xy_state(P, th, warm)) ** 2 @ P.fn)
    thetas = _ladder(energy, ps, np.pi / np.ptp(P.fn), n_starts, maxiter, seed)
    return _with_probs(thetas, lambda th: np.abs(xy_state(P, th, warm)) ** 2)


def train_xy(problems, ps=range(0, 5), n_starts=3, maxiter=400, seed=0, warm=False):
    """D: ONE set of XY-QAOA angles minimising the mean standardised energy over several
    (training) instances. Returns {p: theta} (``.nfev`` counts mean-energy evaluations,
    each of which runs the circuit once per training instance); use with ``xy_state``."""
    energy = lambda th: float(np.mean([np.abs(xy_state(P, th, warm)) ** 2 @ P.fn for P in problems]))
    g_scale = np.pi / np.mean([np.ptp(P.fn) for P in problems])
    return _ladder(energy, ps, g_scale, n_starts, maxiter, seed)


def run_penalty(P, ps=range(0, 5), lam_factor=1.1, n_starts=3, maxiter=400, seed=0):
    """A: standard QAOA on H = f + lam (sum x - K)^2. Returns {p: (theta, probs over feasible)}."""
    E = energies(P.inst, lam_factor * P.inst["penalty_threshold"])
    energy = lambda th: float(np.abs(qaoa_state(th, E, P.n)) ** 2 @ E)
    thetas = _ladder(energy, ps, np.pi / np.ptp(E), n_starts, maxiter, seed)
    return _with_probs(thetas, lambda th: (np.abs(qaoa_state(th, E, P.n)) ** 2)[P.masks])


def run_warm(P, ps=range(0, 5), lam_factor=1.1, eps=0.25, n_starts=3, maxiter=400, seed=0):
    """C: warm-start QAOA on the same penalised H as A. Returns {p: (theta, probs over feasible)}."""
    E = energies(P.inst, lam_factor * P.inst["penalty_threshold"])
    ang = warm_angles(P.inst, eps)
    energy = lambda th: float(np.abs(warm_state(th, E, P.n, ang)) ** 2 @ E)
    thetas = _ladder(energy, ps, np.pi / np.ptp(E), n_starts, maxiter, seed)
    return _with_probs(thetas, lambda th: (np.abs(warm_state(th, E, P.n, ang)) ** 2)[P.masks])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(P, probs, Ns=(10, 100)):
    """Exact metrics of a distribution given by ``probs`` over the feasible portfolios.

    valid        P(sample is feasible)                      (the rest is invalid)
    rbar         mean approximation ratio of the feasible samples
    p_opt        P(sample is the optimal portfolio)
    shots_opt    expected shots until the optimum appears (1 / p_opt)
    best_of_N    expected ratio of the best feasible sample among N shots
                 (0 if none of the N shots is feasible)
    """
    probs = np.asarray(probs, float)
    pv = probs.sum()
    order = np.argsort(-P.r)
    r_sorted, cum = P.r[order], np.cumsum(probs[order])
    out = {"valid": pv, "rbar": float(probs @ P.r / pv), "p_opt": float(probs[P.iopt]),
           "shots_opt": float(1 / probs[P.iopt]) if probs[P.iopt] > 0 else np.inf}
    for N in Ns:
        at_least = 1 - (1 - cum) ** N              # P(best of N >= r_sorted[k])
        exact = np.diff(np.concatenate([[0.0], at_least]))
        out[f"best_of_{N}"] = float(exact @ r_sorted)
    return out


def random_probs(P, kind):
    """'all': uniform over all 2^n bitstrings. 'feasible': uniform over feasible ones (= Dicke)."""
    return np.full(P.d, 1 / 2 ** P.n if kind == "all" else 1 / P.d)


# --------------------------------------------------------------------------- #
# Classical baseline with an evaluation counter
# --------------------------------------------------------------------------- #
def greedy_local_search(inst):
    """Greedy construction (add the asset that lowers f the most) + best-improvement
    1-swap local search. Returns (selected, value, number of f evaluations)."""
    mu, S, q, K, n = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"], inst["n_assets"]
    evals = 0

    def f(sel):
        nonlocal evals
        evals += 1
        x = np.zeros(n)
        x[list(sel)] = 1
        return q * x @ S @ x - mu @ x

    sel = set()
    for _ in range(K):
        sel.add(min((i for i in range(n) if i not in sel), key=lambda i: f(sel | {i})))
    best = f(sel)
    while True:
        cand = min(((f(sel - {i} | {j}), i, j) for i in sel for j in range(n) if j not in sel))
        if cand[0] >= best - 1e-15:
            return sorted(sel), best, evals
        best, sel = cand[0], sel - {cand[1]} | {cand[2]}
