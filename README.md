# Qiskiteros · Reto 2: QAOA para selección de cartera

Soluciones de los niveles **Beginner** e **Intermediate** del reto 2 del *BasQ Qiskit Fall Fest 2026*: selección de cartera con restricción de presupuesto.
- **Beginner:** QAOA con penalización, con **precios reales** (Yahoo Finance), comprobado contra el óptimo exacto por fuerza bruta.
- **Intermediate, ruta variacional:** QAOA con mixer XY que respeta la restricción, sobre datos reales.
- **Intermediate, ruta QML:** un generador cuántico (máquina de Born) que solo produce carteras válidas, comparado con *baselines* clásicos y con un modelo generativo clásico (datos sintéticos).
- **Comparativa sin atajos:** fuerza bruta, QAOA estándar, QAOA con mixer XY y máquina de Born, todos como circuitos reales de Qiskit entrenados solo con shots y en igualdad de condiciones, frente a cinco métodos clásicos.

> Elegir exactamente **K** de **n** activos minimizando  `f(x) = q·xᵀΣx − μᵀx`
> (riesgo menos rentabilidad), con la restricción `Σxᵢ = K` codificada como penalización `λ(Σxᵢ − K)²`.

## Estructura

| Ruta | Contenido |
|---|---|
| [`notebooks/beginner_solution.ipynb`](notebooks/beginner_solution.ipynb) | **La solución**, con datos reales y versión corta: datos, solución exacta, Hamiltoniano con penalización, QAOA con Qiskit, experimentos sobre p y λ, mixer XY y conclusiones |
| [`notebooks/beginner_solution_detallado.ipynb`](notebooks/beginner_solution_detallado.ipynb) | La misma solución con todas las explicaciones, más robustez en 10 carteras reales y prueba fuera de muestra |
| [`notebooks/intermediate_solution.ipynb`](notebooks/intermediate_solution.ipynb) | **Intermediate, ruta variacional**: QAOA con mixer XY sobre datos reales |
| [`notebooks/intermediate_qml_born.ipynb`](notebooks/intermediate_qml_born.ipynb) | **Intermediate, ruta QML** (máquina de Born, datos sintéticos): generador cuántico, cómo entrenarlo, comparación con métodos clásicos, compilación y ruido |
| [`notebooks/comparativa.ipynb`](notebooks/comparativa.ipynb) | **Comparativa sin atajos**: qué hace cada método, quién acierta la cartera óptima, coste en hardware, ruido, ventajas y desventajas |
| [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) | Tutorial original del reto (QAOA para Max-Cut) |
| [`src/quantum/portfolio_data.py`](src/quantum/portfolio_data.py) | Generador del dataset sintético y verificación por fuerza bruta |
| [`src/quantum/portfolio_qaoa.py`](src/quantum/portfolio_qaoa.py) | Hamiltoniano, simulador QAOA rápido, métricas, barridos y mixer XY |
| [`data/portfolio_beginner.json`](data/portfolio_beginner.json) | Las 4 instancias con su solución de referencia |
| [`src/quantum/portfolio_data_yfinance.py`](src/quantum/portfolio_data_yfinance.py) | Instancias con precios **reales** de Yahoo Finance: dataset con splits train/val/test y `make_instance` para carteras a medida |
| [`data/portfolio_yfinance_beginner.json`](data/portfolio_yfinance_beginner.json) | 30 instancias reales de 6–10 activos |
| [`data/portfolio_yfinance_intermediate.json`](data/portfolio_yfinance_intermediate.json) | 30 instancias reales de 12–16 activos, con restricción sectorial adicional |
| [`data/raw/yfinance_monthly_close.csv`](data/raw/yfinance_monthly_close.csv) | Precios mensuales en caché (2012–2026, 41 activos + SPY) |
| [`tests/test_datasets.py`](tests/test_datasets.py) | Tests del dataset real (`uv run --with pytest pytest tests -q`) |
| [`src/quantum/portfolio_qml.py`](src/quantum/portfolio_qml.py) | Generador que conserva el peso de Hamming: simulador en el subespacio válido, gradiente adjunto, CVaR, entrenamiento (Adam / SPSA) y circuito de Qiskit |
| [`src/quantum/portfolio_classical.py`](src/quantum/portfolio_classical.py) | *Baselines* clásicos: exhaustivo, greedy, relajación de Markowitz, búsqueda local, *simulated annealing* y política Plackett–Luce con REINFORCE |
| [`src/quantum/portfolio_compare.py`](src/quantum/portfolio_compare.py) | Comparativa sin atajos: circuito de Dicke, QAOA estándar y XY con `QAOAAnsatz`, máquina de Born, entrenamiento solo con shots (Aer, SPSA/COBYLA) |
| [`results/comparison.json`](results/comparison.json) | Los 108 entrenamientos cuánticos de la comparativa |
| [`data/portfolio_intermediate.json`](data/portfolio_intermediate.json) | Las 4 instancias del Intermediate (12–20 activos) |

## Puesta en marcha

Requiere [uv](https://docs.astral.sh/uv/) y Python ≥ 3.13.

```bash
uv sync                                        # instala las dependencias
uv run python -m quantum.portfolio_data                # regenera y verifica el dataset sintético Beginner
uv run python -m quantum.portfolio_data intermediate   # ... y el sintético Intermediate (ruta QML)
uv run python -m quantum.portfolio_data_yfinance       # regenera el dataset real desde el CSV (--download para bajar precios)
uv run python -m quantum.portfolio_qaoa                # comprobaciones QAOA contra Qiskit + barrido de ejemplo
uv run python -m quantum.portfolio_qml                 # comprobaciones del generador contra Qiskit
uv run python -m quantum.portfolio_compare             # comparativa sin atajos (~30 min en 16 núcleos)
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

### Dataset con datos reales (yfinance)

El dataset sintético es útil para validar, pero es demasiado limpio. Para la solución y para los pasos siguientes (transferir parámetros, inicializaciones aprendidas, modelos QML) hay un dataset con rentabilidades mensuales **reales** de 41 activos de 8 sectores (acciones de gran capitalización, más GLD, SLV y TLT). Cada instancia tiene el **mismo esquema** que las sintéticas, así que todo `portfolio_qaoa` funciona igual.

```bash
uv run python -m quantum.portfolio_data_yfinance --download   # descarga precios y genera
uv run python -m quantum.portfolio_data_yfinance              # regenera desde el CSV, sin red
```

```python
from quantum.portfolio_data_yfinance import load_split, make_instance, as_sector_instance
train = load_split("beginner", "train")        # {nombre: instancia}; también "val", "test" o None
inst = make_instance(["AAPL", "JNJ", "GLD", "XOM"], "2019-11", "2024-10", K=2, q=3)   # cartera a medida
```

- **Reproducible:** los precios se descargan **una vez** y se guardan en `data/raw/yfinance_monthly_close.csv`. Yahoo revisa sus datos, así que la referencia es el CSV.
- **μ y Σ se estiman** con 36–72 meses de historia, así que llevan ruido de estimación y están en escala mensual (μ ~ 10⁻², Σ ~ 10⁻³).
- **Rarezas reales**, detectadas automáticamente (`quirks`): GOOG/GOOGL y V/MA casi idénticos (número de condición de hasta ~3800), GLD/TLT como coberturas, TSLA/NVDA como activos lotería, y ventanas con la caída de 2020 o la de 2022.
- **Sin filtro de gap:** hay casi-empates y varias carteras con r ≥ 0.95. K, q, activos y ventana varían entre instancias: 30 instancias por nivel, con split 6/2/2 por tamaño.
- **El split es temporal:** el test evalúa fuera de muestra en los últimos 24 meses (2024-11 → 2026-10), la validación en los 24 anteriores, y las ventanas de train terminan antes.
- **Campos extra:** `returns_in_sample` / `returns_out_of_sample`, `relaxation` (relajación continua, para warm-start), `classical_baselines` (top-K, mínimo riesgo, greedy, greedy + búsqueda local 1-swap, relajación redondeada) y `difficulty`. En el nivel intermedio, `sector_constrained` añade un límite de activos por sector que **siempre cambia el óptimo**, con su propia solución exacta; `as_sector_instance(inst)` sirve para puntuar contra ella.
- **Sesgo de supervivencia:** el universo son grandes empresas de hoy, elegidas a posteriori.

> Ojo: greedy + búsqueda local encuentra el óptimo en las 60 instancias. A estos tamaños, el baseline clásico es muy fuerte.

## Resultados

Instancia `real6`: elegir 3 de AAPL, JPM, JNJ, XOM, KO y GLD (6 qubits, q = 3). μ y Σ se estiman con 60 meses reales (2019-11 a 2024-10). Simulación sin ruido, 4096 muestras. Detalle completo en el notebook. La cartera óptima es **Apple + J&J + oro**; "los 3 de mayor rentabilidad" es casi la peor (ratio 0.12).

**1. Ratio de aproximación frente a la profundidad p.** Con λ = 1.1× el umbral, el ratio medio de las carteras válidas sube de 0.64 (azar) a **0.82** con p = 2 y 0.84 con p = 5, y P(óptimo) pasa de 1.6 % a **5.5 %**. La mejora se concentra en las dos primeras capas: con p = 5 la energía sigue bajando, pero P(óptimo) y la validez empeoran. En las 10 carteras reales de 6 activos del dataset se repite el patrón (ratio mediano 0.56 → 0.85), con mucha variación entre instancias (P(óptimo) con p = 5 entre el 3 % y el 44 %).

**2. Fuerza de la penalización λ frente a validez.** Por debajo del umbral, el estado fundamental es inválido: con datos reales, por una cartera con **menos** activos de los pedidos. Por encima, la validez sube de forma monótona (45 % → 97 %), pero la calidad cae hasta el nivel del azar (0.81 → 0.63). Con datos reales la penalización funciona peor que con datos sintéticos: hace falta λ ≈ 5× el umbral para superar el 80 % de válidas.

**Más allá.** Un mixer XY con estado inicial de Dicke, que conserva la restricción por construcción, consigue con p = 1 un 100 % de válidas, un ratio de 0.86 y P(óptimo) = 17.8 %, tres veces la mejor configuración con penalización. Es una simulación idealizada.

| Método | Válidas | Ratio medio | P(óptimo) |
|---|---|---|---|
| Azar (p = 0) | 31 % | 0.64 | 1.6 % |
| Penalización, λ = 1.1×, p = 2 | 46 % | 0.82 | 5.5 % |
| Penalización, λ = 2×, p = 2 | 59 % | 0.76 | 6.0 % |
| Mixer XY, p = 1 | 100 % | 0.86 | 17.8 % |

**Fuera de muestra.** En los 24 meses siguientes (2024-11 a 2026-10), que no se usan para optimizar, la cartera óptima del modelo queda 11.ª de 20. QAOA resuelve bien el modelo, pero el modelo depende de μ y Σ estimados con el pasado.

## Intermediate: ruta de quantum machine learning

Notebook: [`notebooks/intermediate_qml_born.ipynb`](notebooks/intermediate_qml_born.ipynb). Usa el dataset sintético `data/portfolio_intermediate.json`.

**Instancias.** Hay cuatro, de 12 a 20 activos, generadas con los mismos criterios que las del Beginner, salvo dos cambios:
- el margen mínimo entre el óptimo y el segundo mejor baja al 1 %;
- se exige que el greedy **no** encuentre el óptimo, porque si no el problema sería trivial.

`t16` es la instancia muy restringida: hay que elegir 3 de 16, y solo el 0.85 % de los bitstrings es válido.

| Instancia | Qubits | K | Carteras válidas | Ratio del greedy |
|---|---|---|---|---|
| m12 | 12 | 6 | 924 | 0.986 |
| t16 | 16 | 3 | 560 | 0.918 |
| h16 | 16 | 8 | 12 870 | 0.951 |
| x20 | 20 | 5 | 15 504 | 0.875 |

**Modelo.** Es una *Born machine* que conserva el peso de Hamming:
- empieza en una cartera con K activos;
- aplica capas de `RZ` y puertas de Givens (`XXPlusYYGate`) entre vecinos de una línea;
- se entrena con el **CVaR recocido** (α de 0.01 a 1) del coste de las carteras que genera, sin ver μ ni Σ.

Todas sus muestras son válidas por construcción. Se simula de forma exacta en el subespacio de C(n, K) estados, con gradiente adjunto, y se comprueba contra Qiskit.

**Resultados.**

| Método | P(óptimo): m12 / t16 / h16 / x20 | Coste |
|---|---|---|
| QAOA con penalización, p = 2 (`t16`) | — / 0.15 % (55 % válidas) / — / — | — |
| QAOA XY + Dicke, p = 3 (`t16`, ideal) | — / 5.7 % / — / — | — |
| **Generador cuántico, gradiente exacto (ideal)** | **98 % / 99 % / 99 % / 99.7 %** | ~10⁹ shots en hardware |
| Generador cuántico, SPSA solo con shots | 58 % / 95 % / 0 % / 0 % (mejor de 3) | 2.6·10⁵ shots |
| Plackett–Luce + REINFORCE (clásico) | 95 % / 95 % / 92 % / 94 % | 7.7·10⁴ muestras |
| *Simulated annealing* | encuentra el óptimo en 20/20 semillas | 90–490 evaluaciones |

**Conclusiones.**
- **El modelo tiene capacidad de sobra:** en simulación ideal, concentra casi toda la probabilidad en el óptimo con un 100 % de válidas, muy por encima de QAOA.
- **El cuello de botella es entrenarlo con shots.** SPSA solo es fiable en el subespacio más pequeño, y el gradiente exacto costaría ~10⁹ shots. El homólogo clásico, cuya verosimilitud sí es tratable, aprende de forma fiable con muchas menos muestras.
- **A estos tamaños, *simulated annealing* gana a todos.** No hay ni cabe esperar ventaja cuántica.
- **Su ventaja práctica está en el hardware.** En `FakeTorino` (heavy-hex), el generador completo tiene una profundidad de dos qubits unas 6 veces menor que una sola capa de QAOA con penalización.
- **Ruido.** Con el ruido de `FakeTorino`, en `m12` solo el 52 % de los shots es válido. Aun así, el 38 % de todos los shots es la cartera óptima, y tras posfiltrar lo es el 72 % de los válidos.

## Comparativa sin atajos

Todos los métodos cuánticos se comparan en las mismas condiciones:
- son circuitos reales de Qiskit; el estado de Dicke se prepara con un circuito y el mixer XY lo Trotteriza Qiskit;
- se entrenan **solo con mediciones** (Aer, 512 shots por evaluación, 600 evaluaciones);
- usan las mismas semillas y profundidades;
- no usan ninguna información de la fuerza bruta: λ es la cota segura y la configuración se elige por la energía medida.

Detalles en [`notebooks/comparativa.ipynb`](notebooks/comparativa.ipynb).

| Método | ¿Acierta el óptimo? | P(óptimo) por muestra: m12 / t16 / h16 / x20 | Coste |
|---|---|---|---|
| Fuerza bruta (Markowitz exacto) | siempre | — | 560–15 504 evaluaciones |
| **Relajación de Markowitz + búsqueda local** | **siempre** (también en 200/200 instancias aleatorias) | — | 1 QP + 36–75 evaluaciones |
| *Simulated annealing* | 20/20 semillas | — | 90–490 evaluaciones |
| Plackett–Luce (ML clásico) | 4/4 | 95 / 95 / 92 / 94 % | 76 800 muestras |
| QAOA estándar (mixer X) | solo por sorteo | 0.07 / 0.10 / 0.02 / 0 % (≈ azar) | 3·10⁵ shots, 460–1312 CZ |
| QAOA con mixer XY | solo por sorteo | 0.76 / 0.05 / 0.88 / 0 % | 3·10⁵ shots, 1263–5460 CZ |
| **Máquina de Born** | aprende en m12 y t16 | **95 / 99 %** / 0 / 0 % | 3·10⁵ shots, **44–76 CZ** |

- **Lo clásico gana** a estos tamaños.
- **De los métodos cuánticos, solo la máquina de Born aprende** a producir la cartera óptima, y solo en las instancias pequeñas. Además tiene el circuito más corto y es la que mejor aguanta el ruido.
- **El QAOA estándar no supera al azar,** y el XY-QAOA mejora la calidad media pero no encuentra el óptimo.
- **Coste en x20:** los QAOA usaron ~3·10⁴ shots porque COBYLA convergió antes. En las otras instancias, darles el presupuesto completo no cambió nada.

## Notas técnicas

- **Ratio de aproximación normalizado:** `r = (f_peor − f(x)) / (f_peor − f*)`, que vale 1 en el óptimo y 0 en la peor cartera válida. El cociente `f/f*` del tutorial no sirve porque el signo de `f` depende de los datos (en `real4`, la peor cartera sacaría 6.01).
- **Simulador rápido:** como el Hamiltoniano es diagonal, QAOA se simula con numpy. `check_against_qiskit` comprueba que da los mismos resultados que `QAOAAnsatz` y Statevector.
- **Orden de bits:** en las claves de `get_counts()` de Qiskit, el carácter de la derecha es el qubit 0. `sample_metrics` ya lo tiene en cuenta.
- **Orden de parámetros:** `QAOAAnsatz` usa `[β…, γ…]`. Para convertir, usa `to_ansatz_params`.
- **Generador del Intermediate:** `HWPGenerator.circuit(theta)` devuelve el circuito de Qiskit, en el que el qubit i es el activo i. `FeasibleSpace.masks[s]` es el índice de Qiskit del estado s del subespacio. `check_against_qiskit` verifica amplitudes y gradientes.

## Créditos

El tutorial [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) es obra de **Benjamin Tirado** para el BasQ Qiskit Fall Fest 2026 (texto bajo CC BY 4.0, código bajo Apache 2.0). Cita original: *B. Tirado, Combinatorial Optimization with QAOA: Max-Cut, tutorial notebook, BasQ Qiskit Fall Fest, 2026.*
