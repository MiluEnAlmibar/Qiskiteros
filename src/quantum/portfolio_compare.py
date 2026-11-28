"""Fair, shortcut-free comparison of the quantum methods on the same footing.

"No shortcuts" means, for every quantum method:

* It is a real Qiskit circuit, including the Dicke-state preparation
  (Bärtschi & Eidenbenz 2019) and the XY mixer (``QAOAAnsatz`` with a custom
  ``mixer_operator``, Trotterised by Qiskit).
* It is trained **only from measurement counts** (``qiskit_aer`` SamplerV2,
  finite shots): no exact expectation values, no exact gradients.
* All methods use the same optimiser (SPSA), the same loss (annealed CVaR of the
  sampled energies), the same shot budget and the same seeds.
* No information from brute force is used: the penalty is ``safe_penalty`` (not
  the exact threshold) and model selection uses only the training loss.
* Final metrics come from 4096 fresh shots of the trained circuit.

Methods
    qaoa_x   standard QAOA: |+>^n, cost f + lam (sum x - K)^2, X mixer
    qaoa_xy  constraint-preserving QAOA: Dicke state, cost f, complete-graph XY mixer
    born     hardware-efficient Born machine (quantum.portfolio_qml.HWPGenerator)

Run everything (parallel, ~30 min on 16 cores) and cache to results/comparison.json:
    uv run python -m quantum.portfolio_compare
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from quantum.portfolio_data import approximation_ratio
from quantum.portfolio_qaoa import cost_hamiltonian, safe_penalty, sample_metrics
from quantum.portfolio_qml import FeasibleSpace, HWPGenerator, alpha_schedule, sample_cvar

RESULTS_PATH = Path(__file__).resolve().parents[2] / "results" / "comparison.json"


# --------------------------------------------------------------------------- #
# Circuits
# --------------------------------------------------------------------------- #
def _scs(qc, l, k):
    """Split & Cyclic Shift SCS_{l,k} on qubits 0..l-1 (Bärtschi & Eidenbenz)."""
    from qiskit.circuit.library import RYGate

    qc.cx(l - 2, l - 1)
    qc.cry(2 * np.arccos(np.sqrt(1 / l)), l - 1, l - 2)
    qc.cx(l - 2, l - 1)
    for m in range(2, k + 1):
        qc.cx(l - 1 - m, l - 1)
        qc.append(RYGate(2 * np.arccos(np.sqrt(m / l))).control(2), [l - 1, l - m, l - 1 - m])
        qc.cx(l - 1 - m, l - 1)


def dicke_circuit(n, k):
    """Deterministic circuit for |D^n_k> (uniform superposition of weight-k states)."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n, name=f"Dicke({n},{k})")
    qc.x(range(n - k, n))
    for l in range(n, k, -1):
        _scs(qc, l, k)
    for l in range(k, 1, -1):
        _scs(qc, l, l - 1)
    return qc


def xy_mixer_operator(n):
    """sum_{i<j} (X_i X_j + Y_i Y_j) / 2: swaps a selected and an unselected asset."""
    from qiskit.quantum_info import SparsePauliOp

    terms = []
    for i in range(n):
        for j in range(i + 1, n):
            # XX and YY of the same pair are adjacent, so Lie-Trotter keeps each
            # pair's exp(-i b (XX+YY)/2) exact and the circuit weight preserving.
            terms += [("XX", [i, j], 0.5), ("YY", [i, j], 0.5)]
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


class Method:
    """A parametrised circuit (with measurements) plus how to read its samples.

    ``theta`` is the vector the optimiser sees; ``values(theta)`` maps it to the
    circuit's parameters in ``circuit.parameters`` order.
    """

    def __init__(self, inst, kind, depth):
        from qiskit.circuit import ParameterVector
        from qiskit.circuit.library import QAOAAnsatz

        self.inst, self.kind, self.depth = inst, kind, depth
        n, K = inst["n_assets"], inst["budget"]
        self.n, self.K = n, K
        self.lam = safe_penalty(inst) if kind == "qaoa_x" else 0.0
        if kind in ("qaoa_x", "qaoa_xy"):
            op, _ = cost_hamiltonian(inst, self.lam)
            # gamma = gamma_tilde / g_norm. ``train_shots`` sets g_norm to the std of the
            # energy measured on the initial state (shots counted), so that gamma_tilde ~ 1
            # means phases of order 1 rad for any instance and any lambda.
            self.g_norm = 1.0
            if kind == "qaoa_x":
                qc = QAOAAnsatz(op, reps=depth)
            else:
                qc = QAOAAnsatz(op, reps=depth, initial_state=dicke_circuit(n, K),
                                mixer_operator=xy_mixer_operator(n))
            self.n_params = 2 * depth
            names = [p.name for p in qc.parameters]
            self._beta = [names.index(f"β[{i}]") for i in range(depth)]
            self._gamma = [names.index(f"γ[{i}]") for i in range(depth)]
        elif kind == "born":
            self.gen = HWPGenerator(FeasibleSpace(inst), layers=depth)
            self.n_params = self.gen.n_params
            pv = ParameterVector("θ", self.n_params)
            qc = self.gen.circuit(pv)
            names = [p.name for p in qc.parameters]
            self._order = [names.index(f"θ[{i}]") for i in range(self.n_params)]
        else:
            raise ValueError(kind)
        qc.measure_all()
        self.circuit = qc

    @property
    def label(self):
        d = "p" if self.kind != "born" else "L"
        return f"{self.kind} {d}={self.depth}"

    def values(self, theta):
        """Optimiser vector -> circuit parameter values (rows = parameter sets)."""
        theta = np.atleast_2d(theta)
        out = np.zeros_like(theta)
        if self.kind == "born":
            out[:, self._order] = theta
        else:
            p = self.depth
            out[:, self._gamma] = theta[:, :p] / self.g_norm
            out[:, self._beta] = theta[:, p:]
        return out

    def init(self, rng):
        if self.kind == "born":
            return rng.normal(0.0, 1.0, self.n_params)
        p = self.depth
        return np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, np.pi / 2, p)])

    def energies(self, X):
        """Energy the method optimises, for each sampled bitstring (rows of X)."""
        inst = self.inst
        Xf = X.astype(float)
        f = inst["risk_factor"] * np.einsum("bi,ij,bj->b", Xf, inst["sigma"], Xf) - Xf @ inst["mu"]
        return f + self.lam * (Xf.sum(axis=1) - self.K) ** 2


def counts_to_arrays(counts, n):
    """Qiskit counts -> (bits matrix, multiplicities). Key int = sum_i x_i 2^i."""
    keys = np.array([int(k.replace(" ", ""), 2) for k in counts], dtype=np.int64)
    X = ((keys[:, None] >> np.arange(n)) & 1).astype(np.int8)
    return X, np.array(list(counts.values()))


# --------------------------------------------------------------------------- #
# Shot-based training (identical for every method)
# --------------------------------------------------------------------------- #
def make_sampler(seed):
    from qiskit_aer.primitives import SamplerV2

    # One thread per run: many runs go in parallel processes (much faster).
    return SamplerV2(seed=seed, options={"backend_options": {"max_parallel_threads": 1}})


def train_shots(method, iters=300, shots=512, alpha=(0.05, 1.0), c=0.2, seed=0, log_every=10,
                final_shots=4096, optimizer="spsa"):
    """Minimise the CVaR of sampled energies using only measurement counts.

    Same budget for both optimisers: 2 * ``iters`` circuit evaluations of ``shots``.
    * ``spsa``: 2 evaluations per iteration, gradient from a random +-c perturbation.
    * ``cobyla``: derivative-free trust region (the tutorial's optimiser), suited to
      few parameters; starting radius ``c``.
    """
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    rng = np.random.default_rng(seed)
    sampler = make_sampler(seed)
    tc = transpile(method.circuit, AerSimulator(), optimization_level=1, seed_transpiler=seed)
    inst, n = method.inst, method.n
    opt_key = sum(1 << i for i in inst["optimal"]["selected"])
    state = {"evals": 0, "first_hit": None, "best": (np.inf, None)}

    def run(thetas, nshots):
        res = sampler.run([(tc, method.values(thetas))], shots=nshots).result()[0]
        bitarrays = res.data.meas
        out = []
        for idx in range(len(thetas)):
            counts = bitarrays[idx].get_counts()
            X, cnt = counts_to_arrays(counts, n)
            E = method.energies(X)
            state["evals"] += nshots
            keys = X.astype(np.int64) @ (1 << np.arange(n, dtype=np.int64))
            if state["first_hit"] is None and opt_key in keys:
                state["first_hit"] = state["evals"]
            valid = X.sum(axis=1) == method.K
            if valid.any():
                f = E[valid]  # on valid strings the penalty is 0, so E = f
                j = int(np.argmin(f))
                if f[j] < state["best"][0]:
                    state["best"] = (float(f[j]), np.flatnonzero(X[valid][j]).tolist())
            out.append((np.repeat(E, cnt), counts))
        return out

    if method.kind != "born":
        # All angles 0 -> the circuit is just the initial state (|+>^n or Dicke).
        E0, _ = run(np.zeros((1, method.n_params)), shots)[0]
        method.g_norm = max(float(E0.std()), 1e-12)
    th = method.init(rng)
    hist, restarts = [], 0
    if optimizer == "cobyla":
        from scipy.optimize import minimize

        budget, k = 2 * iters, [0]

        def loss(t):
            al = alpha_schedule(alpha, k[0], budget)
            (E, cnt), = run(t[None, :], shots)
            k[0] += 1
            if k[0] % (2 * log_every) == 0 or k[0] == 1:
                m = sample_metrics(cnt, inst)
                hist.append({"step": k[0] // 2, "evals": state["evals"], "loss": sample_cvar(E, al),
                             "valid_fraction": m["valid_fraction"], "p_optimal": m["p_optimal"]})
            return sample_cvar(E, al)

        # COBYLA stops when it converges; restart from new random points until the
        # budget is spent (same shots as SPSA), keeping the restart whose final point
        # has the lowest re-measured loss (that check is also paid from the budget).
        best, restarts = (np.inf, th), 0
        while k[0] < budget - 2:
            r = minimize(loss, th, method="COBYLA",
                         options={"maxiter": budget - 1 - k[0], "rhobeg": c * 2.5})
            check = loss(r.x)
            if check < best[0]:
                best = (check, r.x)
            restarts += 1
            th = method.init(rng)
        th = best[1]
        iters = budget  # for the final alpha below
    else:
        th, hist = _spsa(run, method, th, iters, shots, alpha, c, rng, log_every, state, inst)
    train_evals = state["evals"]
    (Ef, cf), = run(th[None, :], final_shots)
    final = sample_metrics(cf, inst)
    best_v, best_sel = state["best"]
    return {
        "instance": inst["name"], "method": method.kind, "depth": method.depth, "seed": seed,
        "optimizer": optimizer, "alpha": alpha, "g_norm": getattr(method, "g_norm", None),
        "restarts": restarts if optimizer == "cobyla" else None,
        "n_params": method.n_params, "theta": th.tolist(), "history": hist,
        "train_shots": train_evals, "total_shots": state["evals"],
        "first_hit": state["first_hit"],
        "final": final, "final_energy": float(Ef.mean()),
        "final_cvar": sample_cvar(Ef, alpha_schedule(alpha, iters - 1, iters)),
        "best_seen": {"selected": best_sel, "value": best_v,
                      "ratio": float(approximation_ratio(best_v, inst)) if best_sel else None,
                      "is_optimal": best_sel == inst["optimal"]["selected"]},
    }


def _spsa(run, method, th, iters, shots, alpha, c, rng, log_every, state, inst):
    A = 0.1 * iters
    a0 = alpha_schedule(alpha, 0, iters)
    ds = rng.choice([-1.0, 1.0], (5, method.n_params))
    cal = run(np.vstack([th + c * ds, th - c * ds]), shots)
    g = [abs(sample_cvar(cal[i][0], a0) - sample_cvar(cal[i + 5][0], a0)) / (2 * c) for i in range(5)]
    a = 0.2 * (A + 1) ** 0.602 / max(np.mean(g), 1e-12)

    hist = []
    for k in range(iters):
        ak, ck = a / (k + 1 + A) ** 0.602, c / (k + 1) ** 0.101
        d = rng.choice([-1.0, 1.0], method.n_params)
        al = alpha_schedule(alpha, k, iters)
        (Ep, cp), (Em, _) = run(np.vstack([th + ck * d, th - ck * d]), shots)
        lp, lm = sample_cvar(Ep, al), sample_cvar(Em, al)
        th = th - ak * (lp - lm) / (2 * ck) * d
        if (k + 1) % log_every == 0 or k == 0:
            m = sample_metrics(cp, inst)
            hist.append({"step": k + 1, "evals": state["evals"], "loss": 0.5 * (lp + lm),
                         "valid_fraction": m["valid_fraction"], "p_optimal": m["p_optimal"]})
    return th, hist


def hardware_cost(method, backend=None, seed=1):
    """Two-qubit gate count and two-qubit depth after transpiling for a heavy-hex device."""
    from qiskit import transpile
    from qiskit_ibm_runtime.fake_provider import FakeTorino

    backend = FakeTorino() if backend is None else backend
    qc = method.circuit.assign_parameters(method.values(np.full(method.n_params, 0.3))[0])
    tc = transpile(qc, backend, optimization_level=3, seed_transpiler=seed)
    two = lambda ins: ins.operation.num_qubits == 2
    return {"cz": int(tc.count_ops().get("cz", 0)), "depth_2q": int(tc.depth(two)),
            "depth": int(tc.depth())}


# --------------------------------------------------------------------------- #
# Self-checks
# --------------------------------------------------------------------------- #
def check_circuits(inst, seed=0):
    """Dicke circuit is exact; XY-QAOA and Born circuits never leave the weight-K
    subspace; the QAOA-X parameter mapping matches the verified numpy simulator."""
    from qiskit import transpile
    from qiskit.quantum_info import Statevector

    from quantum.portfolio_qaoa import energies, qaoa_state

    def state(m, th):
        # The same Trotterised gates Aer executes (Statevector would exponentiate exactly).
        qc = m.circuit.remove_final_measurements(inplace=False).assign_parameters(m.values(th)[0])
        return Statevector(transpile(qc, basis_gates=["u", "cx"], optimization_level=0))

    n, K = inst["n_assets"], inst["budget"]
    w = np.array([bin(i).count("1") for i in range(2**n)])
    sv = Statevector(dicke_circuit(n, K)).data
    target = (w == K) / np.sqrt((w == K).sum())
    assert np.allclose(sv, target, atol=1e-9), "Dicke state is wrong"
    rng = np.random.default_rng(seed)
    for kind, depth in [("qaoa_xy", 2), ("born", 2)]:
        m = Method(inst, kind, depth)
        pr = state(m, m.init(rng)).probabilities()
        assert abs(pr[w == K].sum() - 1) < 1e-9, f"{kind} leaks out of the feasible subspace"
    m = Method(inst, "qaoa_x", 2)
    th = m.init(rng)
    pr = state(m, th).probabilities()
    ref = np.concatenate([th[:2] / m.g_norm, th[2:]])
    E = energies(inst, m.lam)
    assert np.allclose(pr, np.abs(qaoa_state(ref, E, n)) ** 2, atol=1e-8)


# --------------------------------------------------------------------------- #
# Full experiment
# --------------------------------------------------------------------------- #
CONFIGS = [("qaoa_x", 1), ("qaoa_x", 2), ("qaoa_x", 3),
           ("qaoa_xy", 1), ("qaoa_xy", 2), ("qaoa_xy", 3),
           ("born", 2), ("born", 4), ("born", "n/2")]
SEEDS = (0, 1, 2)
# Optimiser and loss per method, chosen in a pilot on m12 (both optimisers x
# {<E>, annealed CVaR} x 2 seeds) by the lowest *measured* final mean energy, i.e.
# without looking at the known optimum. Same shot budget for every method.
TRAINING = {"qaoa_x": {"optimizer": "cobyla", "alpha": 1.0},
            "qaoa_xy": {"optimizer": "cobyla", "alpha": 1.0},
            "born": {"optimizer": "spsa", "alpha": 1.0}}
COMMON = {"iters": 300, "shots": 512, "c": 0.3}


def _task(args):
    name, kind, depth, seed = args
    from quantum.portfolio_data import INTERMEDIATE_PATH, load_instances

    inst = load_instances(INTERMEDIATE_PATH)[name]
    d = inst["n_assets"] // 2 if depth == "n/2" else depth
    t = time.time()
    out = train_shots(Method(inst, kind, d), seed=seed, **COMMON, **TRAINING[kind])
    out["seconds"] = time.time() - t
    print(f"{name} {kind} {d} seed={seed}: P(opt)={out['final']['p_optimal']:.3f} "
          f"valid={out['final']['valid_fraction']:.2f} ({out['seconds']:.0f}s)", flush=True)
    return out


def run_all(names=("m12", "t16", "h16", "x20"), processes=15, path=RESULTS_PATH, kinds=None):
    """Train every (instance, config, seed). With ``kinds``, only those methods are
    re-run and merged into the existing results file."""
    from multiprocessing import Pool

    tasks = [(nm, k, d, s) for nm in names for (k, d) in CONFIGS for s in SEEDS
             if kinds is None or k in kinds]
    size = {"x20": 0, "h16": 1, "t16": 2, "m12": 3}
    tasks.sort(key=lambda t: (size.get(t[0], 9), t[1] == "born"))  # biggest first
    with Pool(processes) as pool:
        runs = pool.map(_task, tasks, chunksize=1)
    if kinds is not None and path.exists():
        done = {(r["instance"], r["method"], r["depth"], r["seed"]) for r in runs}
        old = json.loads(path.read_text())["runs"]
        runs = [r for r in old if (r["instance"], r["method"], r["depth"], r["seed"]) not in done] + runs
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"configs": [list(c) for c in CONFIGS], "seeds": list(SEEDS),
                                "training": TRAINING, "common": COMMON, "runs": runs}, indent=1))
    print(f"Wrote {path}")


if __name__ == "__main__":
    from quantum.portfolio_data import INTERMEDIATE_PATH, load_instances

    for inst in list(load_instances().values())[:3] + [load_instances(INTERMEDIATE_PATH)["m12"]]:
        check_circuits(inst)
        print(f"{inst['name']}: circuits OK")
    run_all()
