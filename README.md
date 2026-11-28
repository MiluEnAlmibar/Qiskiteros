# Qiskiteros · Reto 2: QAOA para selección de cartera

Solución del **nivel Beginner** del reto 2 del *BasQ Qiskit Fall Fest 2026*: selección de cartera con restricción de presupuesto resuelta con QAOA y comprobada contra el óptimo exacto por fuerza bruta.

> Elegir exactamente **K** de **n** activos minimizando  `f(x) = q·xᵀΣx − μᵀx`
> (riesgo menos rentabilidad), con la restricción `Σxᵢ = K` codificada como penalización `λ(Σxᵢ − K)²`.

## Estructura

| Ruta | Contenido |
|---|---|
| [`notebooks/beginner_solution.ipynb`](notebooks/beginner_solution.ipynb) | **La solución**: formulación, QAOA con Qiskit, experimentos sobre p y λ, y conclusiones |
| [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) | Tutorial original del reto (QAOA para Max-Cut) |
| [`src/quantum/portfolio_data.py`](src/quantum/portfolio_data.py) | Generador del dataset sintético y verificación por fuerza bruta |
| [`src/quantum/portfolio_qaoa.py`](src/quantum/portfolio_qaoa.py) | Hamiltoniano, simulador QAOA rápido, métricas, barridos y mixer XY |
| [`data/portfolio_beginner.json`](data/portfolio_beginner.json) | Las 4 instancias con su solución de referencia |
| [`src/quantum/portfolio_data_realistic.py`](src/quantum/portfolio_data_realistic.py) | Generador del dataset "realista" (menos ideal), con splits train/val/test |
| [`data/portfolio_realistic_beginner.json`](data/portfolio_realistic_beginner.json) | 30 instancias de 6–10 activos para entrenar |
| [`data/portfolio_realistic_intermediate.json`](data/portfolio_realistic_intermediate.json) | 30 instancias de 12–16 activos, con restricción sectorial adicional |
| [`src/quantum/portfolio_data_yfinance.py`](src/quantum/portfolio_data_yfinance.py) | Igual, pero con precios **reales** de Yahoo Finance (yfinance) |
| [`data/portfolio_yfinance_*.json`](data/) | 30 + 30 instancias reales (mismos tamaños y splits) |
| [`data/raw/yfinance_monthly_close.csv`](data/raw/yfinance_monthly_close.csv) | Precios mensuales en caché (2012–2026, 41 activos + SPY) |

## Puesta en marcha

Requiere [uv](https://docs.astral.sh/uv/) y Python ≥ 3.13.

```bash
uv sync                                        # instala las dependencias
uv run python -m quantum.portfolio_data        # regenera y verifica el dataset
uv run python -m quantum.portfolio_qaoa        # comprobaciones contra Qiskit + barrido de ejemplo
uv run --with jupyter jupyter lab              # abre los notebooks
```

## Demo web

The web demo runs a FastAPI backend and a Vite frontend. Install the backend
dependencies and generate the Qiskit QAOA result once:

```bash
cd backend && uv sync
uv run python -m app.qaoa
cd .. && ./run.sh
```

`run.sh` checks for `uv`, Node.js 18+, and npm. It validates the frontend
dependencies and runs `npm ci` from the checked-in lockfile when needed.

The web interface uses the historical MSCI World top-25 proxy throughout; the
dataset selector has been removed. QAOA caches cover all three datasets with the
default five-stock selection, risk aversion 1.0, equal allocation, and
exact-cardinality constraint. The top-25 cache uses Qiskit Aer’s bounded-memory
matrix-product-state simulator; its result is sampled and approximate. The
top-25 Markowitz result is also cached from the exact five-stock subset search.
For other positive risk-aversion values, the QAOA endpoint reuses a matching
settings cache when available; otherwise it calculates the result and stores it
for subsequent requests.
To regenerate the caches from `backend/`, run:

```sh
uv run python -m app.markowitz_cache
uv run python -m app.qaoa
```

Both algorithms optimize the selection of exactly five stocks and assign each a
20% allocation. The classical search evaluates every five-stock subset using
that equal-weighted portfolio objective; QAOA encodes the same fixed-cardinality
objective in its binary cost Hamiltonian.

The existing growth simulator is available at `/chart`; the default `/` route
opens the new `/advisor` page. The advisor accepts an existing basket and uses
feasible-subspace QAOA to recommend up to three sequential one-for-one swaps.
The Advisor lets users tune risk aversion (λ, from 0.1 to 5.0) and the maximum
number of swaps; QAOA and the classical comparison use the same settings.
After a recommendation, it scrolls to a graph of the original, QAOA, and classical
baskets across the selected dataset period as equal-weight portfolios normalized
to 100; the algorithm comparison appears below the graph.
The results view hides the holding and settings controls; “Try again” clears the
results and returns to those controls.
Classical Advisor recommendations are cached by dataset, holdings, risk
aversion, and swap limit, so repeated requests—including the default settings—
reuse the exact result.
Each QAOA round maps one qubit to each stock: a `1` means sell for a held stock
or buy for an unheld stock. Its initial state is a product of one-excitation W
states, and its XY mixer preserves one excitation in each group. This guarantees
exactly one sale and one purchase in every sample without penalty terms. The
next round runs only after the prior move improves the equal-weight mean-variance
utility. The classical comparison exhaustively evaluates every one-swap option
at each step and takes the best improving move; it is exact for each local
decision, but not a global search over multi-swap sequences.

## Dataset

Los datos son sintéticos: no pretenden ser realistas, sino **fiables** para hacer pruebas. Se generan con semillas fijas, y solo se acepta una instancia si cumple todo esto:

- Σ es simétrica y definida positiva (modelo de factores más ruido propio de cada activo).
- Los números se redondean **antes** de calcular el óptimo, así que el óptimo guardado es exacto para los datos del fichero.
- El óptimo válido es único y supera al segundo mejor por al menos un 5 % del rango de valores.
- El óptimo **no** coincide ni con "los K de mayor rentabilidad" ni con "los K de menor riesgo".

| Instancia | Qubits | K | Carteras válidas | Umbral exacto de λ |
|---|---|---|---|---|
| tiny | 4 | 2 | 6 | 0.0698 |
| small | 6 | 3 | 20 | 0.1479 |
| medium | 8 | 4 | 70 | 0.0950 |
| large | 10 | 4 | 210 | 0.1150 |

Cada instancia incluye, calculado por fuerza bruta: el óptimo y las 5 mejores carteras, el valor de la peor cartera válida (para normalizar el ratio de aproximación) y el **umbral exacto de λ**, que es el valor mínimo para que el estado de menor energía del Hamiltoniano penalizado sea la cartera óptima.

### Proxy histórico descargado (2012–2017)

[`data/msci_world_top100_proxy_2012_2017.csv`](data/msci_world_top100_proxy_2012_2017.csv) contiene cierres mensuales ajustados de 100 empresas seleccionadas a partir del [ranking de capitalización de 2012](https://marketcapranked.com/rankings/2012/), con precios obtenidos de Yahoo Finance. El rango va de mayo de 2012 a diciembre de 2017 (68 meses). [`data/msci_world_top100_proxy_2012_2017_metadata.json`](data/msci_world_top100_proxy_2012_2017_metadata.json) registra tickers, divisas, fuentes y metodología.

Es un **proxy**, no una lista oficial de componentes del MSCI World: se excluyeron emisores y sufijos de cotización conocidos de mercados emergentes y se eligieron las primeras 100 empresas restantes con datos disponibles. La fuente del ranking no ofrece una clasificación histórica completa por domicilio; los nombres y tickers también pueden reflejar cambios posteriores. Los precios permanecen en la divisa de cotización y no incluyen conversión FX. El panel empieza en mayo de 2012 porque META no cotizaba antes de su salida a bolsa; enero–abril se omitieron para todas las empresas y no se imputaron precios.

[`data/msci_world_top10_proxy_2012_2017.csv`](data/msci_world_top10_proxy_2012_2017.csv) is the ten highest-ranked stocks from that proxy, in the same 68-month period. The optimizer uses annualized statistics computed from those monthly local-currency returns; it optimizes and displays the same period, so results are in-sample rather than an out-of-sample backtest. The web UI also contains the derived optimizer inputs and price series for this smaller dataset.

[`data/msci_world_top25_proxy_2012_2017.csv`](data/msci_world_top25_proxy_2012_2017.csv) contains the first 25 available companies by source rank from the same proxy, with the same period and methodology. The web picker displays company favicons where available and falls back to ticker initials if a logo cannot be loaded.

### Dataset realista (para entrenar)

El dataset anterior es útil para validar, pero es demasiado limpio. Para los pasos siguientes (transferir parámetros, inicializaciones aprendidas, modelos QML) hay un segundo dataset, menos ideal, generado con `uv run python -m quantum.portfolio_data_realistic`. Cada instancia tiene el **mismo esquema**, así que todo `portfolio_qaoa` funciona igual.

```python
from quantum.portfolio_data_realistic import load_split, as_sector_instance
train = load_split("beginner", "train")        # {nombre: instancia}; también "val", "test" o None
```

Qué lo hace menos ideal:

- μ y Σ se **estiman** a partir de 36–72 meses de rentabilidades simuladas: modelo de mercado + sectores, colas gruesas (t de Student) y meses de crisis. Por eso llevan ruido de estimación y están en escala mensual (μ ~ 10⁻², Σ ~ 10⁻³).
- Rarezas aleatorias, registradas en `quirks`: activos **gemelos** (Σ casi singular, número de condición de hasta ~2500), **coberturas** con beta negativa y activos **lotería** de volatilidad muy alta.
- **Sin filtro de gap:** hay casi-empates (gap relativo de hasta 10⁻⁴) y hasta 27 carteras con r ≥ 0.95.
- K, q, número de sectores y longitud del histórico varían entre instancias. 30 instancias por nivel, con split 6/2/2 por tamaño (train/val/test).

Campos nuevos: `returns_in_sample` / `returns_out_of_sample` (para evaluar fuera de muestra), `relaxation` (relajación continua, para warm-start), `classical_baselines` (top-K, mínimo riesgo, greedy, greedy + búsqueda local 1-swap, relajación redondeada) y `difficulty`. En el nivel intermedio, `sector_constrained` añade un límite de activos por sector que **siempre cambia el óptimo**, con su propia solución exacta. `as_sector_instance(inst)` sirve para puntuar contra esa solución.

> Ojo: greedy + búsqueda local encuentra el óptimo en 59 de las 60 instancias. A estos tamaños, el baseline clásico es muy fuerte.

### Dataset con datos reales (yfinance)

Mismo proceso, mismo esquema y mismas comprobaciones, pero con rentabilidades mensuales reales de 41 activos de 8 sectores (acciones de gran capitalización, más GLD, SLV y TLT):

```bash
uv run python -m quantum.portfolio_data_yfinance --download   # descarga precios y genera
uv run python -m quantum.portfolio_data_yfinance              # regenera desde el CSV, sin red
```

```python
from quantum.portfolio_data_yfinance import load_split
test = load_split("intermediate", "test")
```

- Los precios se descargan **una vez** y se guardan en `data/raw/yfinance_monthly_close.csv`. Yahoo revisa sus datos, así que la referencia es el CSV.
- **El split es temporal:** el test evalúa fuera de muestra en los últimos 24 meses (2024-11 → 2026-10), la validación en los 24 anteriores, y las ventanas de train terminan antes.
- Las rarezas ahora son reales y se detectan automáticamente (`quirks`): GOOG/GOOGL y V/MA casi idénticos (número de condición de hasta ~3800), GLD/TLT como coberturas, TSLA/NVDA como activos lotería, y ventanas con la caída de 2020 o la de 2022.
- **Sesgo de supervivencia:** el universo son grandes empresas de hoy, elegidas a posteriori. Conviene mencionarlo en la memoria.

## Resultados

Instancia `small` (6 qubits), simulación sin ruido, 4096 muestras. Detalle completo en el notebook.

**1. Ratio de aproximación frente a la profundidad p.** Con λ cerca del umbral (1.1×), el ratio medio de las carteras válidas sube de 0.63 (azar) a **0.74** con p = 5, y la probabilidad de obtener el óptimo pasa de 1.7 % a **6.4 %**. Con λ = 2× no mejora (≈ 0.63): las capas extra se dedican a cumplir la restricción y no a elegir mejores carteras.

**2. Fuerza de la penalización λ frente a validez.** Por debajo del umbral, el estado fundamental del Hamiltoniano es inválido. Por encima, la validez sube de forma monótona (62 % → 99 %), pero la calidad cae hasta el nivel del azar (0.72 → 0.62). Es un compromiso entre validez y calidad; la mejor elección práctica es λ ≈ 1.1–2× el umbral, con posprocesado de las muestras inválidas.

**Más allá.** Un mixer XY con estado inicial de Dicke, que conserva la restricción por construcción, consigue con p = 1 un 100 % de válidas, un ratio de 0.82 y P(óptimo) = 14.6 %, mejor que cualquier configuración con penalización. Es una simulación idealizada.

| Método | Válidas | Ratio medio | P(óptimo) |
|---|---|---|---|
| Azar (p = 0) | 31 % | 0.62 | 1.6 % |
| Penalización, λ = 1.1×, p = 5 | 61 % | 0.74 | 6.4 % |
| Penalización, λ = 2×, p = 5 | 96 % | 0.63 | 5.1 % |
| Mixer XY, p = 1 | 100 % | 0.82 | 14.6 % |

## Notas técnicas

- **Ratio de aproximación normalizado:** `r = (f_peor − f(x)) / (f_peor − f*)`, que vale 1 en el óptimo y 0 en la peor cartera válida. El cociente `f/f*` del tutorial no sirve porque `f` es negativa.
- **Simulador rápido:** como el Hamiltoniano es diagonal, QAOA se simula con numpy. `check_against_qiskit` comprueba que da los mismos resultados que `QAOAAnsatz` y Statevector.
- **Orden de bits:** en las claves de `get_counts()` de Qiskit, el carácter de la derecha es el qubit 0. `sample_metrics` ya lo tiene en cuenta.
- **Orden de parámetros:** `QAOAAnsatz` usa `[β…, γ…]`. Para convertir, usa `to_ansatz_params`.

## Créditos

El tutorial [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) es obra de **Benjamin Tirado** para el BasQ Qiskit Fall Fest 2026 (texto bajo CC BY 4.0, código bajo Apache 2.0). Cita original: *B. Tirado, Combinatorial Optimization with QAOA: Max-Cut, tutorial notebook, BasQ Qiskit Fall Fest, 2026.*
