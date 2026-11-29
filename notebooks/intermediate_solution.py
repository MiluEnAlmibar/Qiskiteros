"""Reto 2 · nivel intermediate, versión mínima del cuaderno intermediate_solution.ipynb.

Compara cinco variantes de QAOA con el azar y con un baseline clásico (greedy + búsqueda local)
en las 6 instancias de test (12-16 qubits), con p = 4 y métricas exactas:
  A  QAOA con castigo (solución beginner)    B  mixer XY (siempre carteras válidas)
  C  pista clásica (warm start)              D  XY con ángulos aprendidos en train
  E  XY con pista y ángulos aprendidos en train
Reutiliza la caché del cuaderno (results/intermediate_runs.json); sin ella tarda ~1 h.
Uso:  uv run python notebooks/intermediate_solution.py
"""
import json
from pathlib import Path

import numpy as np

from quantum.portfolio_data import approximation_ratio
from quantum.portfolio_data_yfinance import load_split
from quantum.portfolio_intermediate import (Problem, greedy_local_search, metrics, run_penalty, run_warm,
                                            run_xy, train_xy, warm_angles, warm_state, xy_state)
from quantum.portfolio_qaoa import energies, qaoa_state

PS, N_STARTS, MAXITER, SEED, LAM = list(range(5)), 3, 400, 0, 1.1
SHOTS_PER_STEP = 1000      # disparos para estimar la energía en cada paso del optimizador (hardware real)
CACHE = Path(__file__).resolve().parents[1] / "results" / "intermediate_runs.json"

data = load_split("intermediate")
test = {k: Problem(v) for k, v in sorted(data.items(), key=lambda kv: (kv[1]["n_assets"], kv[0]))
        if v["split"] == "test"}
train = [Problem(v) for k, v in sorted(data.items()) if v["split"] == "train" and v["n_assets"] <= 14]

config = {"PS": PS, "N_STARTS": N_STARTS, "MAXITER": MAXITER, "SEED": SEED, "LAM_FACTOR": LAM}
cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
if cache.get("config") != config:
    cache = {"config": config, "runs": {}, "nfev": {}}
runs, nfev = cache["runs"], cache.setdefault("nfev", {})


def cached(key, optimise, circuits_per_step=1):
    """Ángulos con p = 4; solo optimiza si no están en la caché (guarda también los pasos del optimizador)."""
    if key not in runs or key not in nfev:
        out = optimise()
        runs[key] = {str(p): np.asarray(v[0] if isinstance(v, tuple) else v).tolist() for p, v in out.items()}
        nfev[key] = out.nfev * circuits_per_step
        CACHE.write_text(json.dumps(cache))
    return np.asarray(runs[key][str(PS[-1])], float)


def probs(method, P, th):
    """Probabilidad de cada cartera válida (la masa que falta son carteras inválidas)."""
    if method in "BDE":
        return np.abs(xy_state(P, th, warm=(method == "E"))) ** 2
    E = energies(P.inst, LAM * P.inst["penalty_threshold"])
    psi = qaoa_state(th, E, P.n) if method == "A" else warm_state(th, E, P.n, warm_angles(P.inst))
    return (np.abs(psi) ** 2)[P.masks]


RUN = {"A": lambda P: run_penalty(P, PS, LAM, N_STARTS, MAXITER, SEED),
       "B": lambda P: run_xy(P, PS, N_STARTS, MAXITER, SEED),
       "C": lambda P: run_warm(P, PS, LAM, 0.25, N_STARTS, MAXITER, SEED)}
learned = {"D": cached("D|train", lambda: train_xy(train, PS, N_STARTS, MAXITER, SEED), len(train)),
           "E": cached("E|train", lambda: train_xy(train, PS, N_STARTS, MAXITER, SEED, warm=True), len(train))}

res = {m: [] for m in [*"ABCDE", "azar", "greedy"]}     # por método: (qubits, válidas, mejora, ×azar, coste)
for name, P in test.items():
    r_rand = P.r.mean()
    score = lambda m: ((m["rbar"] - r_rand) / (1 - r_rand), m["p_opt"] * P.d)
    for m in "ABCDE":
        th = learned[m] if m in learned else cached(f"{m}|{name}", lambda: RUN[m](P))
        mt = metrics(P, probs(m, P, th))
        tune = nfev[f"{m}|{name}"] * SHOTS_PER_STEP if m in "ABC" else 0   # D y E no ajustan en el problema nuevo
        res[m].append((P.n, mt["valid"], *score(mt), tune + mt["shots_opt"]))
    res["azar"].append((P.n, 1.0, 0.0, 1.0, P.d))
    sel, val, evals = greedy_local_search(P.inst)
    found = np.isclose(approximation_ratio(val, P.inst), 1)
    res["greedy"].append((P.n, 1.0, approximation_ratio(val, P.inst), P.d if found else 0, evals))

NAMES = {"A": "A · QAOA con castigo (beginner)", "B": "B · mixer XY", "C": "C · pista clásica",
         "D": "D · XY, ángulos aprendidos", "E": "E · XY con pista, ángulos aprendidos",
         "azar": "elegir al azar", "greedy": "clásico: greedy + búsqueda local"}
gm = lambda v: float(np.exp(np.mean(np.log(v))))        # media geométrica (valor típico de cocientes)
sizes = sorted({n for n, *_ in res["azar"]})
print(f"6 instancias de test, p = {PS[-1]}. Coste = intentos hasta ver la mejor cartera en un problema nuevo "
      f"(incluye ajustar los ángulos: {SHOTS_PER_STEP} disparos por paso).\n")
print(f"{'método':<38}{'válidas':>8}{'mejora':>8}{'× azar':>8}" + "".join(f"{f'coste {n}q':>14}" for n in sizes))
for m, rs in res.items():
    rs = np.array(rs)
    costs = "".join(f"{gm(rs[rs[:, 0] == n, 4]):>14,.0f}".replace(",", " ") for n in sizes)
    print(f"{NAMES[m]:<38}{rs[:, 1].mean():>8.0%}{rs[:, 2].mean():>8.0%}{gm(rs[:, 3]):>8.0f}{costs}")
print("\nválidas = carteras con exactamente K activos · mejora = % del camino del azar a la óptima (válidas)"
      " · × azar = cuántas veces más que al azar sale la óptima")
