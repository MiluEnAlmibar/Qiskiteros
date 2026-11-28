# Qiskiteros · Reto 2: QAOA para selección de cartera

Soluciones de los niveles **Beginner** e **Intermediate** del reto 2 del *BasQ Qiskit Fall Fest 2026*: selección de cartera con restricción de presupuesto.
- **Beginner:** QAOA con penalización, comprobado contra el óptimo exacto por fuerza bruta.
- **Intermediate (ruta QML):** un generador cuántico que solo produce carteras válidas, comparado con *baselines* clásicos y con un modelo generativo clásico.
- **Comparativa sin atajos:** fuerza bruta, QAOA estándar, QAOA con mixer XY y máquina de Born, todos como circuitos reales de Qiskit entrenados solo con shots y en igualdad de condiciones, frente a cinco métodos clásicos.

> Elegir exactamente **K** de **n** activos minimizando  `f(x) = q·xᵀΣx − μᵀx`
> (riesgo menos rentabilidad), con la restricción `Σxᵢ = K` codificada como penalización `λ(Σxᵢ − K)²`.

## Estructura

| Ruta | Contenido |
|---|---|
| [`notebooks/beginner_solution.ipynb`](notebooks/beginner_solution.ipynb) | **Beginner**: formulación, QAOA con Qiskit, experimentos sobre p y λ, y conclusiones |
| [`notebooks/intermediate_solution.ipynb`](notebooks/intermediate_solution.ipynb) | **Intermediate**: generador cuántico (QML), cómo entrenarlo, comparación con métodos clásicos, compilación y ruido |
| [`notebooks/comparativa.ipynb`](notebooks/comparativa.ipynb) | **Comparativa sin atajos**: qué hace cada método, quién acierta la cartera óptima, coste en hardware, ruido, ventajas y desventajas |
| [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) | Tutorial original del reto (QAOA para Max-Cut) |
| [`src/quantum/portfolio_data.py`](src/quantum/portfolio_data.py) | Generador del dataset sintético y verificación por fuerza bruta |
| [`src/quantum/portfolio_qaoa.py`](src/quantum/portfolio_qaoa.py) | Hamiltoniano, simulador QAOA rápido, métricas, barridos y mixer XY |
| [`src/quantum/portfolio_qml.py`](src/quantum/portfolio_qml.py) | Generador que conserva el peso de Hamming: simulador en el subespacio válido, gradiente adjunto, CVaR, entrenamiento (Adam / SPSA) y circuito de Qiskit |
| [`src/quantum/portfolio_classical.py`](src/quantum/portfolio_classical.py) | *Baselines* clásicos: exhaustivo, greedy, relajación de Markowitz, búsqueda local, *simulated annealing* y política Plackett–Luce con REINFORCE |
| [`src/quantum/portfolio_compare.py`](src/quantum/portfolio_compare.py) | Comparativa sin atajos: circuito de Dicke, QAOA estándar y XY con `QAOAAnsatz`, máquina de Born, entrenamiento solo con shots (Aer, SPSA/COBYLA) |
| [`results/comparison.json`](results/comparison.json) | Los 108 entrenamientos cuánticos de la comparativa |
| [`data/portfolio_beginner.json`](data/portfolio_beginner.json) | Las 4 instancias del Beginner con su solución de referencia |
| [`data/portfolio_intermediate.json`](data/portfolio_intermediate.json) | Las 4 instancias del Intermediate (12–20 activos) |

## Puesta en marcha

Requiere [uv](https://docs.astral.sh/uv/) y Python ≥ 3.13.

```bash
uv sync                                        # instala las dependencias
uv run python -m quantum.portfolio_data                # regenera y verifica el dataset Beginner
uv run python -m quantum.portfolio_data intermediate   # ... y el Intermediate
uv run python -m quantum.portfolio_qaoa                # comprobaciones QAOA contra Qiskit + barrido de ejemplo
uv run python -m quantum.portfolio_qml                 # comprobaciones del generador contra Qiskit
uv run python -m quantum.portfolio_compare             # comparativa sin atajos (~30 min en 16 núcleos)
uv run --with jupyter jupyter lab              # abre los notebooks
```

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

## Intermediate: ruta de quantum machine learning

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

- **Ratio de aproximación normalizado:** `r = (f_peor − f(x)) / (f_peor − f*)`, que vale 1 en el óptimo y 0 en la peor cartera válida. El cociente `f/f*` del tutorial no sirve porque `f` es negativa.
- **Simulador rápido:** como el Hamiltoniano es diagonal, QAOA se simula con numpy. `check_against_qiskit` comprueba que da los mismos resultados que `QAOAAnsatz` y Statevector.
- **Orden de bits:** en las claves de `get_counts()` de Qiskit, el carácter de la derecha es el qubit 0. `sample_metrics` ya lo tiene en cuenta.
- **Orden de parámetros:** `QAOAAnsatz` usa `[β…, γ…]`. Para convertir, usa `to_ansatz_params`.
- **Generador del Intermediate:** `HWPGenerator.circuit(theta)` devuelve el circuito de Qiskit, en el que el qubit i es el activo i. `FeasibleSpace.masks[s]` es el índice de Qiskit del estado s del subespacio. `check_against_qiskit` verifica amplitudes y gradientes.

## Créditos

El tutorial [`challenge_2_tutorial.ipynb`](challenge_2_tutorial.ipynb) es obra de **Benjamin Tirado** para el BasQ Qiskit Fall Fest 2026 (texto bajo CC BY 4.0, código bajo Apache 2.0). Cita original: *B. Tirado, Combinatorial Optimization with QAOA: Max-Cut, tutorial notebook, BasQ Qiskit Fall Fest, 2026.*
