"""Quantum machine learning route (Intermediate level): a feasible-by-construction
quantum generative model (Born machine) for budget-constrained portfolio selection.

Used by ``notebooks/intermediate_qml_born.ipynb`` on the same real-data instances
(``portfolio_data_yfinance``, level "intermediate") and with the same metrics
(``portfolio_intermediate.metrics``) as the QAOA Intermediate notebook.

Model
-----
A parametrised circuit that **preserves Hamming weight**, so every sample has exactly
K assets and no penalty term is needed:

    |psi(theta)> = L_L ... L_1 |x0>,     |x0> = basis state with K ones
    L_l = [RZ layer]  ->  Givens on pairs (0,1),(2,3),...  ->  Givens on (1,2),(3,4),...

* Givens(theta) on qubits (i, j) is Qiskit's ``XXPlusYYGate(theta, 0)``
  = exp(-i theta/4 (XX + YY)): it only rotates |01> <-> |10>, so it moves a selected
  asset to its neighbour and never changes how many are selected.
* RZ adds relative phases (interference between paths) and is also weight preserving.
  It is skipped in the first layer, where it would only act on |x0> (global phase).
* Only nearest-neighbour gates on a line: maps to heavy-hex hardware without SWAPs
  (unlike the complete-graph XY mixer or the all-to-all penalty term of QAOA).

The model is problem-agnostic: it never sees mu or Sigma. It only learns from the
cost f(x) of the portfolios it generates, like a generative model trained with a
reward. The training loss is the CVaR_alpha of f under the model distribution
(Barkoutsos et al., Quantum 4, 256 (2020)): the mean cost of the best alpha fraction
of samples. alpha = 1 is the plain expectation <f>.

Simulation
----------
Because the circuit never leaves the weight-K subspace, it is simulated exactly in
that subspace (C(n, K) amplitudes instead of 2^n), with analytic gradients via the
adjoint method. ``check_against_qiskit`` asserts the simulator equals Qiskit's
Statevector of ``HWPGenerator.circuit``.

Two training modes:
* ``train_exact``: Adam on the exact CVaR gradient (idealised, statevector).
* ``train_spsa``: SPSA on CVaR estimated from finite shots only (what hardware
  allows: a Born machine has no tractable log-likelihood, so no REINFORCE).
"""

from __future__ import annotations

import itertools

import numpy as np

from quantum.portfolio_data import approximation_ratio


# --------------------------------------------------------------------------- #
# Feasible subspace
# --------------------------------------------------------------------------- #
class FeasibleSpace:
    """All C(n, K) feasible portfolios of an instance, with their costs.

    Row s of ``X`` is a portfolio (X[s, i] = 1 if asset i is selected); rows are
    sorted by the Qiskit basis index sum_i x_i 2^i (``masks``).
    """

    def __init__(self, inst):
        self.inst = inst
        n, K = inst["n_assets"], inst["budget"]
        mu, S, q = inst["mu"], inst["sigma"], inst["risk_factor"]
        combos = np.array(list(itertools.combinations(range(n), K)))
        X = np.zeros((len(combos), n), dtype=np.int8)
        np.put_along_axis(X, combos, 1, axis=1)
        masks = X.astype(np.int64) @ (1 << np.arange(n, dtype=np.int64))
        order = np.argsort(masks)
        self.n, self.K, self.d = n, K, len(X)
        self.X, self.masks = X[order], masks[order]
        self.Z = 1.0 - 2.0 * self.X  # Z eigenvalue of each qubit (+1 for |0>)
        Xf = self.X.astype(float)
        self.f = q * np.einsum("bi,ij,bj->b", Xf, S, Xf) - Xf @ mu
        self.ratio = approximation_ratio(self.f, inst)
        # Standardised cost (as in portfolio_intermediate): comparable across instances.
        self.fn = (self.f - self.f.mean()) / self.f.std()
        self.iopt = int(np.argmin(self.f))
        assert sorted(np.flatnonzero(self.X[self.iopt]).tolist()) == inst["optimal"]["selected"]
        self.f_order = np.argsort(self.f)
        self._pairs = {}

    def index(self, x):
        """Row of a 0/1 asset vector."""
        m = int(np.asarray(x, dtype=np.int64) @ (1 << np.arange(self.n, dtype=np.int64)))
        return int(np.searchsorted(self.masks, m))

    def pair(self, i, j):
        """Rows (a, b) such that a has (x_i, x_j) = (1, 0) and b = a with i, j swapped."""
        key = (i, j)
        if key not in self._pairs:
            a = np.flatnonzero((self.X[:, i] == 1) & (self.X[:, j] == 0))
            b = np.searchsorted(self.masks, self.masks[a] ^ ((1 << i) | (1 << j)))
            self._pairs[key] = (a, b)
        return self._pairs[key]

    def to_counts(self, rows_counts):
        """{row: count} -> Qiskit-style {little-endian key: count} for ``sample_metrics``."""
        return {format(int(self.masks[s]), f"0{self.n}b"): int(c) for s, c in rows_counts.items()}


# --------------------------------------------------------------------------- #
# Losses on a distribution over the feasible space
# --------------------------------------------------------------------------- #
def cvar(p, f, alpha, order=None):
    """CVaR_alpha (mean of the best alpha probability mass) and d CVaR / d p."""
    order = np.argsort(f) if order is None else order
    cum = np.cumsum(p[order])
    kb = min(int(np.searchsorted(cum, alpha - 1e-12)), len(f) - 1)  # boundary state
    tail, fb = order[:kb], f[order[kb]]
    before = cum[kb - 1] if kb > 0 else 0.0
    value = (p[tail] @ f[tail] + fb * (alpha - before)) / alpha
    w = np.zeros_like(f)
    w[tail] = (f[tail] - fb) / alpha
    return float(value), w


def alpha_schedule(alpha, t, steps):
    """CVaR level at step t. ``alpha`` is a float or (alpha_0, alpha_1), annealed
    geometrically: a small alpha first (explore, reward only the best samples), then
    alpha -> 1 (plain <f>) to concentrate all the probability on the best portfolio.
    A fixed small alpha stalls: any distribution with alpha mass on the optimum
    already minimises CVaR_alpha. Fixed alpha = 1 collapses onto local minima."""
    if np.isscalar(alpha):
        return float(alpha)
    a0, a1 = alpha
    return float(a0 * (a1 / a0) ** (t / max(steps - 1, 1)))


def sample_cvar(costs, alpha):
    """CVaR_alpha estimated from a batch of sampled costs."""
    c = np.sort(costs)
    k = max(1, int(np.ceil(alpha * len(c))))
    return float(c[:k].mean())


def distribution_metrics(p, space):
    """Exact (shot-noise free) metrics of a distribution over the feasible space."""
    return {"valid_fraction": 1.0, "mean_ratio_valid": float(p @ space.ratio),
            "p_optimal": float(p[space.iopt]),
            "p_top5": float(p[space.f_order[:5]].sum())}


# --------------------------------------------------------------------------- #
# Hamming-weight-preserving generator
# --------------------------------------------------------------------------- #
def spread_state(n, K):
    """K ones spread evenly over the line (a neutral initial portfolio)."""
    x = np.zeros(n, dtype=int)
    x[np.round(np.linspace(0, n - 1, K)).astype(int)] = 1
    return x


class HWPGenerator:
    def __init__(self, space, layers, x0=None):
        self.space, self.layers = space, layers
        n = space.n
        self.x0 = spread_state(n, space.K) if x0 is None else np.asarray(x0, dtype=int)
        assert self.x0.sum() == space.K
        self.i0 = space.index(self.x0)
        self.gates = []  # (kind, qubits, first param index)
        k = 0
        for layer in range(layers):
            if layer > 0:
                self.gates.append(("rz", None, k))
                k += n
            for start in (0, 1):
                for i in range(start, n - 1, 2):
                    self.gates.append(("xy", (i, i + 1), k))
                    k += 1
        self.n_params = k

    # -- simulation ---------------------------------------------------------- #
    def _apply(self, psi, gate, theta, sign=1.0):
        kind, qb, k = gate
        if kind == "rz":
            psi *= np.exp(-0.5j * sign * (self.space.Z @ theta[k:k + self.space.n]))
        else:
            a, b = self.space.pair(*qb)
            c, s = np.cos(theta[k] / 2), -1j * sign * np.sin(theta[k] / 2)
            pa, pb = psi[a], psi[b]
            psi[a], psi[b] = c * pa + s * pb, s * pa + c * pb
        return psi

    def state(self, theta):
        psi = np.zeros(self.space.d, dtype=complex)
        psi[self.i0] = 1.0
        for g in self.gates:
            psi = self._apply(psi, g, theta)
        return psi

    def probs(self, theta):
        p = np.abs(self.state(theta)) ** 2
        return p / p.sum()

    def grad_linear(self, theta, w, psi=None):
        """Gradient of sum_s w_s p_s(theta) by the adjoint method (w held fixed)."""
        psi = self.state(theta) if psi is None else psi.copy()
        lam = w * psi
        grad = np.zeros(self.n_params)
        for g in reversed(self.gates):
            kind, qb, k = g
            if kind == "rz":
                # d/dphi_i: 2 Re <lam| -i Z_i/2 |psi> = sum_s z_si Im(conj(lam_s) psi_s)
                grad[k:k + self.space.n] = self.space.Z.T @ np.imag(np.conj(lam) * psi)
            else:
                a, b = self.space.pair(*qb)
                # generator sigma_x / 2 on the {a, b} pair
                ov = np.conj(lam[a]) * psi[b] + np.conj(lam[b]) * psi[a]
                grad[k] = float(np.imag(ov.sum()))
            psi = self._apply(psi, g, theta, sign=-1.0)
            lam = self._apply(lam, g, theta, sign=-1.0)
        return grad

    def loss_and_grad(self, theta, alpha=1.0):
        psi = self.state(theta)
        p = np.abs(psi) ** 2
        val, w = cvar(p, self.space.f, alpha, self.space.f_order)
        return val, self.grad_linear(theta, w, psi)

    def sample(self, theta, shots, rng):
        """{row: count} drawn from the Born distribution."""
        counts = rng.multinomial(shots, self.probs(theta))
        nz = np.flatnonzero(counts)
        return dict(zip(nz.tolist(), counts[nz].tolist()))

    # -- Qiskit ------------------------------------------------------------- #
    def circuit(self, theta, measure=False):
        """Qiskit circuit with the same state (qubit i = asset i).

        ``theta`` can be numbers or a ``ParameterVector`` (symbolic circuit).
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import XXPlusYYGate

        def val(v):
            return float(v) if isinstance(v, (int, float, np.number)) else v

        n = self.space.n
        qc = QuantumCircuit(n)
        for i in np.flatnonzero(self.x0):
            qc.x(int(i))
        for kind, qb, k in self.gates:
            if kind == "rz":
                for i in range(n):
                    qc.rz(val(theta[k + i]), i)
            else:
                qc.append(XXPlusYYGate(val(theta[k]), 0.0), list(qb))
        if measure:
            qc.measure_all()
        return qc


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def init_params(gen, scale, rng):
    """Random angles. Small ``scale`` = start close to |x0> (a warm start if x0 is good)."""
    return rng.normal(0.0, scale, gen.n_params)


def train_exact(gen, alpha=(0.01, 1.0), steps=600, lr=0.05, scale=1.0, seed=0, theta0=None,
                log_every=10):
    """Adam on the exact gradient of the (annealed) CVaR. Returns dict(theta, history)."""
    rng = np.random.default_rng(seed)
    th = init_params(gen, scale, rng) if theta0 is None else np.array(theta0, float)
    m = np.zeros_like(th)
    v = np.zeros_like(th)
    b1, b2, eps = 0.9, 0.999, 1e-8
    hist = []
    for t in range(1, steps + 1):
        a = alpha_schedule(alpha, t - 1, steps)
        val, g = gen.loss_and_grad(th, a)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        th = th - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
        if t % log_every == 0 or t == 1:
            hist.append({"step": t, "alpha": a, "loss": val,
                         **distribution_metrics(gen.probs(th), gen.space)})
    p = gen.probs(th)
    return {"theta": th, "energy": float(p @ gen.space.f), "history": hist}


def train_restarts(gen, restarts=4, seed=0, **kw):
    """Several random initialisations; keep the one with the lowest final <f>.

    Selecting by <f> uses only the training objective, never the known optimum.
    """
    runs = [train_exact(gen, seed=seed + r, **kw) for r in range(restarts)]
    best = min(runs, key=lambda r: r["energy"])
    return {**best, "runs": runs}


def train_joint(gen, spaces, alpha=(0.01, 1.0), steps=600, lr=0.05, scale=1.0, seed=0):
    """ONE set of angles minimising the mean standardised CVaR over several instances.

    All instances must have the same n and K, so the circuit (and its state) is the
    same for all of them; only the costs differ. Used for the parameter-transfer test.
    """
    rng = np.random.default_rng(seed)
    th = init_params(gen, scale, rng)
    m, v = np.zeros_like(th), np.zeros_like(th)
    for t in range(1, steps + 1):
        a = alpha_schedule(alpha, t - 1, steps)
        psi = gen.state(th)
        p = np.abs(psi) ** 2
        w = np.mean([cvar(p, sp.fn, a, sp.f_order)[1] for sp in spaces], axis=0)
        g = gen.grad_linear(th, w, psi)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        th = th - lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    p = gen.probs(th)
    return {"theta": th, "energy": float(np.mean([p @ sp.fn for sp in spaces]))}


def train_spsa(gen, alpha=(0.01, 1.0), iters=500, shots=256, a=None, c=0.1, scale=1.0, seed=0,
               theta0=None, log_every=10, A=None):
    """SPSA on CVaR estimated from ``shots`` samples per circuit (2 circuits / iter).

    Every evaluation of f is counted in ``history[i]['evals']`` so that the sample
    cost can be compared with classical methods. ``a`` is calibrated (Spall's rule)
    so that the first step moves the angles by ~0.2 rad on average.
    """
    rng = np.random.default_rng(seed)
    th = init_params(gen, scale, rng) if theta0 is None else np.array(theta0, float)
    f = gen.space.f
    A = 0.1 * iters if A is None else A
    evals, seen_best, first_hit = 0, np.inf, None

    def est(theta, a):
        nonlocal evals, seen_best, first_hit
        rows = gen.sample(theta, shots, rng)
        costs = np.repeat(f[list(rows)], list(rows.values()))
        evals += shots
        if first_hit is None and gen.space.iopt in rows:
            first_hit = evals
        seen_best = min(seen_best, costs.min())
        return sample_cvar(costs, a)

    if a is None:
        gs = []
        for _ in range(10):
            d = rng.choice([-1.0, 1.0], gen.n_params)
            a0 = alpha_schedule(alpha, 0, iters)
            gs.append(abs(est(th + c * d, a0) - est(th - c * d, a0)) / (2 * c))
        a = 0.2 * (A + 1) ** 0.602 / max(np.mean(gs), 1e-12)
    hist = []
    for k in range(iters):
        ak, ck = a / (k + 1 + A) ** 0.602, c / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], gen.n_params)
        al = alpha_schedule(alpha, k, iters)
        fp, fm = est(th + ck * d, al), est(th - ck * d, al)
        th = th - ak * (fp - fm) / (2 * ck) * d
        if (k + 1) % log_every == 0 or k == 0:
            p = gen.probs(th)
            hist.append({"step": k + 1, "evals": evals, "loss": 0.5 * (fp + fm),
                         "best_seen_ratio": float(approximation_ratio(seen_best, gen.space.inst)),
                         **distribution_metrics(p, gen.space)})
    return {"theta": th, "history": hist, "evals": evals, "first_hit": first_hit}


def hardware_gradient_cost(gen, steps, shots_per_circuit=1000, restarts=1):
    """Shots that ``train_exact`` would need on hardware with parameter-shift rules.

    XXPlusYY(theta) = RXX(theta/2) RYY(theta/2) (the two commute), so each Givens
    angle needs 2 + 2 shifted circuits; each RZ angle needs 2. Plus 1 unshifted
    circuit per step to estimate the CVaR weights w.
    """
    n_xy = sum(g[0] == "xy" for g in gen.gates)
    n_rz = gen.n_params - n_xy
    circuits = 4 * n_xy + 2 * n_rz + 1
    return {"circuits_per_step": circuits,
            "total_shots": circuits * shots_per_circuit * steps * restarts}


# --------------------------------------------------------------------------- #
# Self-checks
# --------------------------------------------------------------------------- #
def check_against_qiskit(inst, layers=2, seed=0):
    """Simulator == Qiskit Statevector; adjoint gradient == finite differences."""
    from qiskit.quantum_info import Statevector

    space = FeasibleSpace(inst)
    gen = HWPGenerator(space, layers)
    rng = np.random.default_rng(seed)
    th = rng.uniform(-np.pi, np.pi, gen.n_params)
    full = Statevector(gen.circuit(th)).data
    psi = gen.state(th)
    assert np.allclose(full[space.masks], psi, atol=1e-10)          # same amplitudes
    assert abs(np.sum(np.abs(full[space.masks]) ** 2) - 1) < 1e-10  # nothing leaks out
    for alpha in (1.0, 0.2):
        _, w = cvar(np.abs(psi) ** 2, space.f, alpha, space.f_order)
        g = gen.grad_linear(th, w)
        e = 1e-6
        for k in rng.choice(gen.n_params, 6, replace=False):
            d = np.zeros(gen.n_params)
            d[k] = e
            num = (w @ gen.probs(th + d) - w @ gen.probs(th - d)) / (2 * e)
            assert abs(num - g[k]) < 1e-6, (k, num, g[k])


# --------------------------------------------------------------------------- #
# Experiments of the notebook (cached, run in parallel)
# --------------------------------------------------------------------------- #
from pathlib import Path

RUNS_PATH = Path(__file__).resolve().parents[2] / "results" / "born_runs.json"
STARTS, STEPS = 3, 600          # random initialisations per depth, Adam steps per run
SPSA_ITERS, SPSA_SHOTS = 2000, 1000   # 2 circuits/iter: ~ the circuit budget of QAOA B


def depths(n):
    return [1, 2, 4, n // 2, n]


def _exact_task(args):
    name, L, seed = args
    from quantum.portfolio_data_yfinance import load_split

    gen = HWPGenerator(FeasibleSpace(load_split("intermediate")[name]), L)
    r = train_exact(gen, steps=STEPS, seed=seed)
    return {"kind": "exact", "instance": name, "L": L, "seed": seed,
            "theta": r["theta"].tolist(), "energy": r["energy"]}


def _spsa_task(args):
    name, seed = args
    from quantum.portfolio_data_yfinance import load_split

    sp = FeasibleSpace(load_split("intermediate")[name])
    gen = HWPGenerator(sp, sp.n)
    r = train_spsa(gen, iters=SPSA_ITERS, shots=SPSA_SHOTS, c=0.2, seed=seed)
    return {"kind": "spsa", "instance": name, "L": sp.n, "seed": seed,
            "theta": np.asarray(r["theta"]).tolist(), "energy": float(gen.probs(r["theta"]) @ sp.f),
            "circuits": 2 * SPSA_ITERS + 20}


def _transfer_task(args):
    test_name, train_names, seed = args
    from quantum.portfolio_data_yfinance import load_split

    data = load_split("intermediate")
    spaces = [FeasibleSpace(data[k]) for k in train_names]
    gen = HWPGenerator(spaces[0], spaces[0].n)
    r = train_joint(gen, spaces, steps=STEPS, seed=seed)
    return {"kind": "transfer", "instance": test_name, "train": train_names, "L": gen.layers,
            "seed": seed, "theta": r["theta"].tolist(), "energy": r["energy"]}


def transfer_pairs(data):
    """For each test instance, the train instances with the same n and K (if any)."""
    out = {}
    for name, inst in sorted(data.items()):
        if inst["split"] != "test":
            continue
        same = sorted(k for k, v in data.items() if v["split"] == "train"
                      and (v["n_assets"], v["budget"]) == (inst["n_assets"], inst["budget"]))
        if same:
            out[name] = same
    return out


def run_experiments(path=RUNS_PATH, processes=15):
    """Train everything the notebook needs and cache it (about 10 min on 16 cores)."""
    import json
    from multiprocessing import Pool

    from quantum.portfolio_data_yfinance import load_split

    data = load_split("intermediate")
    test = sorted(k for k, v in data.items() if v["split"] == "test")
    exact = [(k, L, s) for k in test for L in depths(data[k]["n_assets"]) for s in range(STARTS)]
    exact.sort(key=lambda t: -comb_size(data[t[0]]) * t[1])      # longest first
    spsa = [(k, s) for k in test for s in range(STARTS)]
    transfer = [(k, tr, s) for k, tr in transfer_pairs(data).items() for s in range(STARTS)]
    with Pool(processes) as pool:
        runs = pool.map(_exact_task, exact, chunksize=1)
        runs += pool.map(_spsa_task, spsa, chunksize=1)
        runs += pool.map(_transfer_task, transfer, chunksize=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": {"STARTS": STARTS, "STEPS": STEPS, "SPSA_ITERS": SPSA_ITERS,
                                           "SPSA_SHOTS": SPSA_SHOTS}, "runs": runs}))
    print(f"Wrote {path} ({len(runs)} runs)")


def comb_size(inst):
    from math import comb

    return comb(inst["n_assets"], inst["budget"])


if __name__ == "__main__":
    from quantum.portfolio_data_yfinance import load_split

    for name, inst in sorted(load_split("intermediate", "test").items()):
        check_against_qiskit(inst)
        print(f"{name}: HWP simulator and gradients match Qiskit")
    run_experiments()
