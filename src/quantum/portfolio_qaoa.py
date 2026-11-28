"""QAOA toolkit for the portfolio instances in ``quantum.portfolio_data``.

Two ways to run QAOA on the same penalised Hamiltonian

    H(x) = q x^T Sigma x - mu^T x + lam * (sum(x) - K)^2

* ``cost_hamiltonian(inst, lam)`` -> Qiskit ``SparsePauliOp`` to use with
  ``QAOAAnsatz`` / Estimator / Sampler / real hardware (as in the tutorial).
* ``run_qaoa(inst, p, lam)`` -> fast exact numpy simulation (H is diagonal, so
  the cost layer is just a phase). Use it for sweeps over p and lambda; it is
  checked against Qiskit in ``check_against_qiskit``.

Metrics (``sample_metrics``) are computed on samples, as you would on hardware:
  valid_fraction    fraction of shots with exactly K assets
  mean_ratio_valid  count-weighted mean approximation ratio of the valid shots
  p_optimal         fraction of shots that are exactly the optimal portfolio
  best_ratio        ratio of the best valid shot (the tutorial's metric;
                    ~always 1.0 on small instances, so not useful to compare p)

Bit order: Qiskit count keys are little-endian (rightmost char = qubit 0 =
asset 0). ``sample_metrics`` reverses them for you. Internally, basis index k
has asset i selected iff (k >> i) & 1, which matches Qiskit.

Parameter order: ``run_qaoa`` uses [gamma_1..gamma_p, beta_1..beta_p];
QAOAAnsatz orders its parameters [beta..., gamma...]. Use ``to_ansatz_params``.

Quick start:
    from quantum.portfolio_data import load_instances
    from quantum.portfolio_qaoa import sweep, print_table
    inst = load_instances()["small"]
    print_table(sweep(inst, ps=range(0, 5), lam_factors=[1.1, 2, 5]))
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from quantum.portfolio_data import approximation_ratio, objective


# --------------------------------------------------------------------------- #
# Problem -> energies / Hamiltonian
# --------------------------------------------------------------------------- #
def basis_bits(n):
    """Row k = asset selection of computational basis state k (Qiskit order)."""
    k = np.arange(2**n)
    return ((k[:, None] >> np.arange(n)) & 1).astype(int)


def energies(inst, lam):
    """Penalised energy H(x) of every basis state, index k as in Qiskit."""
    mu, S, q, K = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"]
    X = basis_bits(len(mu)).astype(float)
    f = q * np.einsum("bi,ij,bj->b", X, S, X) - X @ mu
    return f + lam * (X.sum(axis=1) - K) ** 2


def safe_penalty(inst):
    """Upper bound on the penalty threshold computable WITHOUT brute force.

    Any lam above this value guarantees that the ground state of H is feasible.
    It is what you would use on a real instance where you cannot enumerate.
    """
    mu, S, q = inst["mu"], inst["sigma"], inst["risk_factor"]
    off = np.abs(S).sum(axis=1) - np.abs(np.diag(S))
    return float(np.max(mu + q * np.diag(S) + 2 * q * off))


def cost_hamiltonian(inst, lam):
    """Ising form of H via x_i = (1 - Z_i)/2.

    Returns (SparsePauliOp, offset) with H(x) = <x|op|x> + offset.
    """
    from qiskit.quantum_info import SparsePauliOp

    mu, S, q, K = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"]
    n = len(mu)
    # QUBO: x^T A x + b^T x + c   (x_i^2 = x_i)
    A = q * S + lam * np.ones((n, n))
    b = -mu - 2 * lam * K
    c = lam * K**2

    def pauli(*idx):
        s = ["I"] * n
        for i in idx:
            s[i] = "Z"
        return "".join(reversed(s))  # Qiskit: qubit 0 is the rightmost char

    terms, offset = [], c
    for i in range(n):
        lin = b[i] + A[i, i]
        terms.append((pauli(i), -lin / 2))
        offset += lin / 2
        for j in range(i + 1, n):
            w = 2 * A[i, j]
            terms += [(pauli(i, j), w / 4), (pauli(i), -w / 4), (pauli(j), -w / 4)]
            offset += w / 4
    return SparsePauliOp.from_list(terms).simplify(), float(offset)


def to_ansatz_params(theta):
    """[gammas, betas] (this module) -> [betas, gammas] (QAOAAnsatz order)."""
    p = len(theta) // 2
    return np.concatenate([theta[p:], theta[:p]])


# --------------------------------------------------------------------------- #
# Fast exact QAOA simulation
# --------------------------------------------------------------------------- #
def qaoa_state(theta, E, n):
    """|psi> = prod_k e^{-i b_k sum X} e^{-i g_k H} |+>^n."""
    p = len(theta) // 2
    psi = np.full(2**n, 2 ** (-n / 2), dtype=complex)
    for g, b in zip(theta[:p], theta[p:]):
        psi = psi * np.exp(-1j * g * E)
        c, s = np.cos(b), -1j * np.sin(b)
        for i in range(n):  # Rx(2b) on qubit i
            t = psi.reshape(2 ** (n - 1 - i), 2, 2**i)
            t0, t1 = t[:, 0, :].copy(), t[:, 1, :].copy()
            t[:, 0, :] = c * t0 + s * t1
            t[:, 1, :] = s * t0 + c * t1
            psi = t.reshape(-1)
    return psi


def run_qaoa(inst, p, lam, n_starts=10, maxiter=2000, seed=0, init=None):
    """Optimise <H> with COBYLA from several starts and return the best.

    ``init``: optional starting point (e.g. the optimum at p-1 padded with a
    zero layer, which guarantees the energy does not get worse with p).
    Returns dict(theta, energy, probs, E).
    """
    n = inst["n_assets"]
    E = energies(inst, lam)
    if p == 0:
        probs = np.full(2**n, 1 / 2**n)
        return {"theta": np.array([]), "energy": float(probs @ E), "probs": probs, "E": E}

    rng = np.random.default_rng(seed)
    # Scale gamma by the energy spread so random starts are sensible for any lam.
    g_scale = np.pi / max(np.ptp(E), 1e-12)
    starts = [] if init is None else [np.asarray(init, float)]
    while len(starts) < n_starts:
        starts.append(np.concatenate([rng.uniform(0, 2 * g_scale, p), rng.uniform(0, np.pi / 2, p)]))

    def f(th):
        return float(np.abs(qaoa_state(th, E, n)) ** 2 @ E)

    best = min((minimize(f, x0, method="COBYLA", options={"maxiter": maxiter}) for x0 in starts),
               key=lambda r: r.fun)
    probs = np.abs(qaoa_state(best.x, E, n)) ** 2
    return {"theta": best.x, "energy": float(best.fun), "probs": probs / probs.sum(), "E": E}


def sample_counts(probs, shots=4096, seed=0):
    """Sample like a Sampler would; returns Qiskit-style {little-endian key: count}."""
    n = int(np.log2(len(probs)))
    counts = np.random.default_rng(seed).multinomial(shots, probs)
    return {format(k, f"0{n}b"): int(c) for k, c in enumerate(counts) if c}


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def sample_metrics(counts, inst, qiskit_order=True):
    """Metrics from a counts dict (e.g. ``result.data.meas.get_counts()``)."""
    mu, S, q, K = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"]
    opt = set(inst["optimal"]["selected"])
    shots = valid = popt = 0
    ratio_sum, best = 0.0, None
    for key, c in counts.items():
        key = key.replace(" ", "")
        bits = key[::-1] if qiskit_order else key
        x = np.array([int(ch) for ch in bits])
        shots += c
        if x.sum() != K:
            continue
        r = approximation_ratio(objective(x, mu, S, q), inst)
        valid += c
        ratio_sum += c * r
        best = r if best is None else max(best, r)
        if set(np.flatnonzero(x)) == opt:
            popt += c
    return {
        "shots": shots,
        "valid_fraction": valid / shots,
        "mean_ratio_valid": ratio_sum / valid if valid else float("nan"),
        "p_optimal": popt / shots,
        "best_ratio": best if best is not None else float("nan"),
    }


def random_baseline(inst):
    """Mean ratio of a uniformly random valid portfolio (= QAOA at p=0)."""
    X = basis_bits(inst["n_assets"])
    X = X[X.sum(axis=1) == inst["budget"]]
    mu, S, q = inst["mu"], inst["sigma"], inst["risk_factor"]
    return float(np.mean([approximation_ratio(objective(x, mu, S, q), inst) for x in X]))


# --------------------------------------------------------------------------- #
# Sweeps
# --------------------------------------------------------------------------- #
def sweep(inst, ps=range(0, 6), lam_factors=(1.1, 2.0), shots=4096, n_starts=10, seed=0,
          maxiter=2000):
    """Run QAOA for every (lambda, p). lambda = factor * exact penalty threshold.

    For each lambda, depth p is warm-started from the optimum at p-1 plus an
    empty layer, so the optimised energy never increases with p.
    """
    rows = []
    for lf in lam_factors:
        lam = lf * inst["penalty_threshold"]
        prev = None
        for p in ps:
            init = None
            if prev is not None and p == len(prev) // 2 + 1:
                h = len(prev) // 2
                init = np.concatenate([prev[:h], [0.0], prev[h:], [0.0]])
            res = run_qaoa(inst, p, lam, n_starts=n_starts, maxiter=maxiter, seed=seed + p, init=init)
            prev = res["theta"]
            m = sample_metrics(sample_counts(res["probs"], shots, seed=seed + p), inst)
            rows.append({"instance": inst["name"], "lam_factor": lf, "lam": lam, "p": p,
                         "energy": res["energy"], **m, "theta": res["theta"]})
    return rows


def run_qaoa_xy(inst, ps=range(0, 5), n_starts=4, maxiter=1000, seed=0):
    """Constraint-preserving QAOA: Dicke initial state + complete-graph XY mixer.

    Every state it produces has exactly K assets, so no penalty is needed and
    the cost is just f(x). Simulated exactly inside the feasible subspace
    (C(n, K) states), i.e. an idealised version: on hardware the Dicke state
    needs its own preparation circuit and the XY mixer must be Trotterised.
    Returns exact (no shot noise) metrics per depth p, warm-started like ``sweep``.
    """
    import itertools

    mu, S, q, K, n = inst["mu"], inst["sigma"], inst["risk_factor"], inst["budget"], inst["n_assets"]
    feas = np.array([[1 if i in c else 0 for i in range(n)]
                     for c in itertools.combinations(range(n), K)])
    f = np.array([objective(x, mu, S, q) for x in feas])
    r = np.array([approximation_ratio(v, inst) for v in f])
    iopt = int(np.argmax(r))
    # XY mixer restricted to weight-K states: connects states that differ by one 0<->1 swap.
    M = (np.abs(feas[:, None, :] - feas[None, :, :]).sum(axis=2) == 2).astype(float)
    w, V = np.linalg.eigh(M)
    d = len(feas)

    def state(th):
        p = len(th) // 2
        psi = np.full(d, d ** -0.5, dtype=complex)  # Dicke state
        for g, b in zip(th[:p], th[p:]):
            psi = V @ (np.exp(-1j * b * w) * (V.conj().T @ (np.exp(-1j * g * f) * psi)))
        return psi

    rng = np.random.default_rng(seed)
    g_scale = np.pi / np.ptp(f)
    rows, prev = [], None
    for p in ps:
        if p == 0:
            th = np.array([])
        else:
            starts = []
            if prev is not None and len(prev) == 2 * (p - 1):
                starts.append(np.concatenate([prev[:p - 1], [0.0], prev[p - 1:], [0.0]]))
            while len(starts) < n_starts:
                starts.append(np.concatenate([rng.uniform(0, 2 * g_scale, p), rng.uniform(0, np.pi, p)]))
            obj = lambda t: float(np.abs(state(t)) ** 2 @ f)
            th = min((minimize(obj, s, method="COBYLA", options={"maxiter": maxiter}) for s in starts),
                     key=lambda z: z.fun).x
        prev = th
        pr = np.abs(state(th)) ** 2
        rows.append({"instance": inst["name"], "p": p, "valid_fraction": 1.0,
                     "mean_ratio_valid": float(pr @ r), "p_optimal": float(pr[iopt]),
                     "n_feasible": d, "theta": th})
    return rows


def print_table(rows):
    print(f"{'inst':>7} {'lam_x':>6} {'p':>2} {'energy':>9} {'valid':>6} {'r_mean':>7} {'P(opt)':>7} {'r_best':>6}")
    for r in rows:
        print(f"{r['instance']:>7} {r['lam_factor']:>6.2f} {r['p']:>2} {r['energy']:>9.4f} "
              f"{r['valid_fraction']:>6.1%} {r['mean_ratio_valid']:>7.3f} "
              f"{r['p_optimal']:>7.1%} {r['best_ratio']:>6.2f}")


# --------------------------------------------------------------------------- #
# Self-checks
# --------------------------------------------------------------------------- #
def check_against_qiskit(inst, lam=None, p=2, seed=0):
    """Assert Hamiltonian, simulator and metrics agree with Qiskit."""
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.quantum_info import Statevector

    lam = 2 * inst["penalty_threshold"] if lam is None else lam
    n = inst["n_assets"]
    E = energies(inst, lam)
    op, offset = cost_hamiltonian(inst, lam)
    # 1) Pauli Hamiltonian reproduces the energies of every bitstring.
    assert np.allclose(np.real(np.diag(op.to_matrix())) + offset, E, atol=1e-9)
    # 2) Its ground state is the stored optimum when lam > threshold.
    if lam > inst["penalty_threshold"]:
        k = int(np.argmin(E))
        assert list(np.flatnonzero(basis_bits(n)[k])) == inst["optimal"]["selected"]
    # 3) Simulator matches QAOAAnsatz state for random angles.
    theta = np.random.default_rng(seed).uniform(0, 1, 2 * p)
    ans = QAOAAnsatz(op, reps=p).assign_parameters(to_ansatz_params(theta))
    assert np.allclose(Statevector(ans).probabilities(), np.abs(qaoa_state(theta, E, n)) ** 2, atol=1e-8)
    # 4) Metrics read Qiskit keys correctly: a sample of only the optimum.
    opt_key = "".join("1" if i in inst["optimal"]["selected"] else "0" for i in range(n))[::-1]
    m = sample_metrics({opt_key: 100}, inst)
    assert m["valid_fraction"] == 1 and m["p_optimal"] == 1 and abs(m["mean_ratio_valid"] - 1) < 1e-12


if __name__ == "__main__":
    from quantum.portfolio_data import load_instances

    insts = load_instances()
    for inst in insts.values():
        check_against_qiskit(inst)
        print(f"{inst['name']:>7}: checks OK  random_baseline={random_baseline(inst):.3f}  "
              f"threshold={inst['penalty_threshold']:.4f}  safe_penalty={safe_penalty(inst):.4f}")
    print()
    print_table(sweep(insts["tiny"], ps=range(0, 6), lam_factors=[1.1, 2.0]))
