# portfolio_born_machine.py
# Constrained Born Machine for Portfolio Optimization
# K=4 guaranteed: starts in |000000001111>, XY ansatz preserves Hamming weight
#
# SETUP:
#   uv sync                          (classiq and python-dotenv are already dependencies)
#   uv run python -c "import classiq; classiq.authenticate()"   (once; opens the browser)
#
# .env file (never share or commit; it is in .gitignore):
#   API_KEY=your_ibm_key             (IBM_ACCESS_TOKEN also works)
#   IBM_INSTANCE_CRN=crn:v1:...      (optional: looked up from the key if missing)
#   IBM_BACKEND=ibm_fez              (optional: ibm_fez / ibm_marrakesh / ibm_kingston)
#
# RUN:
#   uv run python ibm_sim.py              # Classiq simulator (free, instant)
#   uv run python ibm_sim.py emulate      # IBM noise model, no queue, no QPU time
#   uv run python ibm_sim.py hardware     # real IBM QPU (uses your monthly QPU time)
#   uv run python ibm_sim.py direct       # same circuit via Qiskit straight to IBM (no Classiq login)

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from classiq import *

load_dotenv(Path(__file__).with_name(".env"))
MODE = sys.argv[1] if len(sys.argv) > 1 else "simulator"
assert MODE in ("simulator", "emulate", "hardware", "direct"), \
    "mode must be simulator, emulate, hardware or direct"


def ibm_config(emulate: bool) -> IBMConfig:
    token = os.getenv("IBM_ACCESS_TOKEN") or os.getenv("API_KEY")
    if not token:
        raise SystemExit("No IBM key: set API_KEY (or IBM_ACCESS_TOKEN) in .env")
    crn = os.getenv("IBM_INSTANCE_CRN")
    if not crn:  # look up the instance CRN that this key can use
        from qiskit_ibm_runtime import QiskitRuntimeService
        crn = QiskitRuntimeService(channel="ibm_quantum_platform", token=token).instances()[0]["crn"]
    return IBMConfig(access_token=token, channel="ibm_cloud", instance_crn=crn, emulate=emulate)

# ─────────────────────────────────────────────────────────────────────────────
# XY pair gate: |01><->|10>, leaves |00>,|11> unchanged → Hamming weight fixed
# ─────────────────────────────────────────────────────────────────────────────
@qfunc
def xy_pair(theta: CReal, q0: QBit, q1: QBit):
    CX(q0, q1)
    RY(theta, q0)
    CX(q1, q0)
    RY(-theta, q0)
    CX(q0, q1)

# ─────────────────────────────────────────────────────────────────────────────
# One brick-wall XY layer (even + odd staggered pairs, periodic boundary)
# ─────────────────────────────────────────────────────────────────────────────
@qfunc
def xy_layer(w: CArray[CReal, 12], q: QArray[QBit, 12]):
    # Even pairs
    xy_pair(w[0],  q[0],  q[1])
    xy_pair(w[1],  q[2],  q[3])
    xy_pair(w[2],  q[4],  q[5])
    xy_pair(w[3],  q[6],  q[7])
    xy_pair(w[4],  q[8],  q[9])
    xy_pair(w[5],  q[10], q[11])
    # Odd pairs (periodic: last wraps to first)
    xy_pair(w[6],  q[1],  q[2])
    xy_pair(w[7],  q[3],  q[4])
    xy_pair(w[8],  q[5],  q[6])
    xy_pair(w[9],  q[7],  q[8])
    xy_pair(w[10], q[9],  q[10])
    xy_pair(w[11], q[11], q[0])

# ─────────────────────────────────────────────────────────────────────────────
# 4-layer Born machine ansatz
# weights shape: (4 layers, 12 angles each) = 48 trainable parameters
# ─────────────────────────────────────────────────────────────────────────────
@qfunc
def born_machine(w: CArray[CReal, 48], q: QArray[QBit, 12]):
    xy_layer(w[0:12],  q)
    xy_layer(w[12:24], q)
    xy_layer(w[24:36], q)
    xy_layer(w[36:48], q)

# ─────────────────────────────────────────────────────────────────────────────
# Main circuit
# Init:   |000000001111> — exactly 4 ones (K=4 guaranteed from start)
# Ansatz: XY layers — never change Hamming weight → K=4 on every measurement
# ─────────────────────────────────────────────────────────────────────────────
@qfunc
def main(w: CArray[CReal, 48], q: Output[QArray[QBit, 12]]):
    allocate(12, q)
    # Place exactly 4 ones
    X(q[8])
    X(q[9])
    X(q[10])
    X(q[11])
    # Mix across all C(12,4)=495 valid K=4 states
    born_machine(w, q)


# ─────────────────────────────────────────────────────────────────────────────
# Synthesize
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# DIRECT MODE: the same circuit built in Qiskit and sent straight to IBM
# (no Classiq account needed). Same gates, same qubit order, same weights.
# ─────────────────────────────────────────────────────────────────────────────
def qiskit_born_machine(weights):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(12)
    for i in (8, 9, 10, 11):                 # |000000001111>: exactly 4 ones
        qc.x(i)
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11),        # even
             (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 0)]        # odd (periodic)
    for layer in range(4):
        for k, (a, b) in enumerate(pairs):   # xy_pair(theta, a, b)
            t = weights[12 * layer + k]
            qc.cx(a, b); qc.ry(t, a); qc.cx(b, a); qc.ry(-t, a); qc.cx(a, b)
    qc.measure_all()
    return qc


if MODE == "direct":
    import json
    import numpy as np
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    weights = np.random.default_rng(0).uniform(0, np.pi, 48).tolist()   # same as init_weights below
    qc = qiskit_born_machine(weights)
    token = os.getenv("IBM_ACCESS_TOKEN") or os.getenv("API_KEY")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                   instance=os.getenv("IBM_INSTANCE_CRN"))
    backend = service.backend(os.getenv("IBM_BACKEND", "ibm_fez"))
    isa = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=1).run(qc)
    n2q = sum(v for k, v in isa.count_ops().items() if k in ("cz", "ecr", "cx"))
    print(f"Backend {backend.name}: {n2q} two-qubit gates, depth {isa.depth()}")

    sampler = SamplerV2(mode=backend)
    sampler.options.dynamical_decoupling.enable = True
    sampler.options.twirling.enable_gates = True
    job = sampler.run([isa], shots=1024)
    print(f"Job submitted: {job.job_id()}  (check it at https://quantum.cloud.ibm.com/workloads)")
    counts = job.result()[0].data.meas.get_counts()          # keys are little-endian (qubit 0 on the right)

    shots = sum(counts.values())
    k4 = sum(c for key, c in counts.items() if key.count("1") == 4)
    print(f"\nShots with exactly K=4: {k4 / shots:.1%} (ideal: 100%; the rest are noise errors)")
    print("Most frequent outcomes (q[0]..q[11]):")
    for key, c in sorted(counts.items(), key=lambda kv: -kv[1])[:10]:
        print(f"   {key[::-1]}  K={key.count('1')}  {c}")
    out = Path(__file__).with_name("results") / "ibm" / f"born_machine_{backend.name}_{job.job_id()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"backend": backend.name, "job_id": job.job_id(), "weights": weights,
                               "two_qubit_gates": n2q, "depth": isa.depth(), "counts": counts}, indent=1))
    print(f"Saved {out}")
    sys.exit(0)

qprog = synthesize(main)
if MODE == "simulator":
    show(qprog)  # opens circuit viewer in browser


# ─────────────────────────────────────────────────────────────────────────────
# Example 1: Run on Classiq simulator (free, instant)
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np

init_weights = np.random.default_rng(0).uniform(0, np.pi, 48).tolist()

if MODE == "simulator":
    df = sample(qprog, backend="simulator", num_shots=1024, parameters={"w": init_weights})
else:
    # Examples 2 and 3: real IBM hardware, or its noise model (emulate=True: no queue, no QPU time)
    backend = os.getenv("IBM_BACKEND", "ibm_fez")   # your account: ibm_fez, ibm_marrakesh, ibm_kingston
    print(f"\nRunning on ibm/{backend} ({'noise emulation' if MODE == 'emulate' else 'REAL HARDWARE'})...")
    df = sample(qprog, backend=f"ibm/{backend}", num_shots=1024, parameters={"w": init_weights},
                config=ibm_config(emulate=(MODE == "emulate")))

print(f"\n=== {MODE} results (first 10 rows) ===")
print(df.head(10))

# Check K=4. Ideal simulation: every shot. With noise, some shots will flip bits.
counts_by_k = df["q"].apply(lambda bits: sum(bits))
if MODE == "simulator":
    assert (counts_by_k == 4).all(), "BUG: some shots have wrong K!"
    print(f"\n✅ All {len(df)} unique bitstrings have exactly K=4 ones")
else:
    w = df["count"] if "count" in df else df.get("probability")
    frac = float(w[counts_by_k == 4].sum() / w.sum())
    print(f"\nShots with exactly K=4: {frac:.1%} (the rest are noise errors)")


# ─────────────────────────────────────────────────────────────────────────────
# SPSA training skeleton (plug in your cost function)
# ─────────────────────────────────────────────────────────────────────────────
# def cost(weights):
#     """Expected portfolio return/risk — replace with your Hamiltonian."""
#     df = sample(qprog, backend="simulator", num_shots=512,
#                 parameters={"w": weights.tolist()})
#     # Example: maximize probability of your top-k bitstrings
#     # return -df[df["q"].apply(lambda b: your_score(b))]["probability"].sum()
#     pass
#
# # SPSA update
# def spsa_step(weights, cost_fn, lr=0.1, perturbation=0.05):
#     delta = np.random.choice([-1, 1], size=len(weights))
#     cost_plus  = cost_fn(weights + perturbation * delta)
#     cost_minus = cost_fn(weights - perturbation * delta)
#     grad = (cost_plus - cost_minus) / (2 * perturbation) * delta
#     return weights - lr * grad
#
# weights = np.random.uniform(0, np.pi, 48)
# for step in range(100):
#     weights = spsa_step(weights, cost)
#     if step % 10 == 0:
#         print(f"Step {step:3d}  cost={cost(weights):.4f}")