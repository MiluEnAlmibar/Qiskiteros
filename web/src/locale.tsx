import { createContext, useContext, useEffect, useMemo, useState, type PropsWithChildren } from 'react'

export type Language = 'en' | 'es' | 'fr'

const spanish: Record<string, string> = {
  Language: 'Idioma',
  'Spanish language': 'Idioma español',
  'English language': 'Idioma inglés',
  'This tool is for educational purposes only and does not constitute investment advice.':
    'Esta herramienta tiene fines educativos y no constituye asesoramiento de inversión.',
  'Past performance does not guarantee future results.':
    'La rentabilidad pasada no garantiza resultados futuros.',
  'Quantum Portfolio Optimization': 'Optimización de carteras cuánticas',
  'Quantum Optimization · Stock Picking': 'Optimización cuántica · Selección de acciones',
  'Build your portfolio': 'Crea tu cartera',
  'Pick any number of stocks from the MSCI World top-25 proxy. Then compare your basket against QAOA, a classical optimizer, and the equal-weighted market over the historical period.':
    'Elige acciones del proxy MSCI World de las 25 principales. Después, compara tu cartera con QAOA, un optimizador clásico y el mercado ponderado por igual durante el periodo histórico.',
  'of {count} stocks selected': 'de {count} acciones seleccionadas',
  'Select all': 'Seleccionar todas',
  Clear: 'Quitar selección',
  'Select at least one stock to enter the simulation.': 'Selecciona al menos una acción para iniciar la simulación.',
  'A one-stock basket is bold — and undiversified.': 'Una cartera de una sola acción es atrevida, pero poco diversificada.',
  '{count}-stock basket ready.': 'Cartera de {count} acciones lista.',
  'Run simulation →': 'Iniciar simulación →',
  Risk: 'Riesgo',
  'Exp. return': 'Rent. esperada',
  Correlations: 'Correlaciones',
  'Most correlated: {ticker}': 'Mayor correlación: {ticker}',
  'Least correlated: {ticker}': 'Menor correlación: {ticker}',
  'corr with your basket: {value}': 'correlación con tu cartera: {value}',
  'Best performer in this basket': 'Mejor rendimiento de esta cartera',
  'Weakest performer in this basket': 'Peor rendimiento de esta cartera',
  'Portfolio value over time': 'Valor de la cartera a lo largo del tiempo',
  'Each line shows how a portfolio\'s value changed in the historical proxy data, starting from 100. Past performance is not a forecast.':
    'Cada línea muestra cómo cambió el valor de una cartera en los datos históricos de referencia, partiendo de 100. El rendimiento pasado no predice resultados futuros.',
  'Base value 100 · monthly steps': 'Valor inicial 100 · pasos mensuales',
  Pause: 'Pausar',
  Replay: 'Repetir',
  Play: 'Reproducir',
  Reset: 'Reiniciar',
  'Timeline scrubber': 'Control de la cronología',
  Speed: 'Velocidad',
  'Selection strategies': 'Estrategias de selección',
  'Markowitz and QAOA each select five stocks at 20% apiece. Values update with the playback cursor. Highlighted tickers show each basket\'s best and worst performers at the horizon; results are ordered by final value, highest first.':
    'Markowitz y QAOA seleccionan cinco acciones con un 20 % cada una. Los valores cambian con el cursor. Los símbolos resaltados indican las acciones con mejor y peor rendimiento al final del periodo; los resultados se ordenan por valor final, de mayor a menor.',
  'Historical proxy data — not investment advice. Optimizer estimates use the same period shown (in-sample); prices remain in local listing currencies.':
    'Datos históricos de referencia; no constituyen asesoramiento de inversión. Las estimaciones usan el mismo periodo mostrado (dentro de muestra); los precios se mantienen en la moneda local de cotización.',
  'Historical adjusted-close proxy in local listing currencies; not investment advice.':
    'Datos de cierre ajustado histórico de referencia en las monedas locales de cotización; no constituye asesoramiento de inversión.',
  'Portfolio value uses fixed weights applied to normalized adjusted-close series.':
    'El valor de la cartera aplica ponderaciones fijas a series de cierre ajustado normalizadas.',
  'historical monthly adjusted closes': 'cierres mensuales ajustados históricos',
  'Your Picks': 'Tus selecciones',
  'Your picks': 'Tus selecciones',
  'Your hand-picked basket': 'Tu cartera elegida manualmente',
  'Markowitz selection · five stocks · 20% each': 'Selección Markowitz · cinco acciones · 20 % cada una',
  'QAOA unavailable': 'QAOA no disponible',
  'QAOA (loading)': 'QAOA (cargando)',
  'Loading the precomputed Qiskit result': 'Cargando el resultado precalculado de Qiskit',
  'Qiskit QAOA · depth {depth} · 20% each': 'Qiskit QAOA · profundidad {depth} · 20 % cada una',
  'Portfolio growth simulator': 'Simulador de crecimiento de cartera',
  'Your {count}-stock basket against {classical}, QAOA, and the total market over {period}. The QAOA basket is precomputed using the {simulator}.':
    'Tu cartera de {count} acciones frente a {classical}, QAOA y el mercado en general durante {period}. La cartera QAOA se precalcula con {simulator}.',
  '{count} stocks': '{count} acciones',
  Period: 'Periodo',
  Model: 'Modelo',
  Markowitz: 'Markowitz',
  QAOA: 'QAOA',
  offline: 'sin conexión',
  loading: 'cargando',
  'Markowitz (precomputed)': 'Markowitz (precalculado)',
  'Mean-Variance': 'Media-varianza',
  'Qiskit Aer matrix-product-state simulator': 'simulador de estado producto matricial de Qiskit Aer',
  Sharpe: 'Sharpe',
  'Mean ratio {value}': 'Proporción media {value}',
  '← Change picks': '← Cambiar selección',
  'Top-25 equal weight': 'Las 25 principales con ponderación igual',
  'Qiskit QAOA (precomputed)': 'Qiskit QAOA (precalculado)',
  'Precomputed classical mean-variance optimizer': 'Optimizador clásico media-varianza precalculado',
  'Equal-weighted top-25 proxy': 'Proxy de las 25 principales ponderado por igual',
  'Equal-weighted market': 'Mercado ponderado por igual',
  'Equal-weighted market portfolio': 'Cartera de mercado ponderada por igual',
  'Value': 'Valor',
  'Return': 'Rendimiento',
  '#{rank} · {count} assets': 'N.º {rank} · {count} activos',
  'Mean feasible ratio': 'Proporción media de soluciones factibles',
  'feasible shots': 'muestras factibles',
  'leads': 'lidera',
  'lags at horizon': 'queda rezagada al final del periodo',
  'Mean feasible ratio {ratio} · {percent}% feasible shots':
    'Proporción media factible {ratio} · {percent} % de muestras factibles',
  '{best} leads · {worst} lags at horizon':
    '{best} lidera · {worst} queda rezagada al final del periodo',
  'Portfolio Advisor': 'Asesor de carteras',
  'Improve your portfolio': 'Mejora tu cartera',
  'Select your current holdings. The algorithm': 'Selecciona tus posiciones actuales. El algoritmo',
  ' searches for up to three changes that improve your portfolio’s mean-variance score.':
    ' busca hasta tres cambios que mejoren la puntuación media-varianza de tu cartera.',
  'QAOA scores candidate stock swaps by balancing estimated return and risk. Results are historical, not forecasts or investment advice.':
    'QAOA puntúa posibles cambios de acciones equilibrando el rendimiento estimado y el riesgo. Los resultados son históricos, no predicciones ni asesoramiento de inversión.',
  'Current holdings': 'Posiciones actuales',
  'Choose the stocks currently in your portfolio. The app treats every holding as equally weighted.':
    'Elige las acciones que tienes en cartera. La aplicación asigna el mismo peso a cada posición.',
  'of {count} stocks held': 'de {count} acciones en cartera',
  'Loading the stock universe…': 'Cargando el universo de acciones…',
  'Could not load stock universe': 'No se pudo cargar el universo de acciones',
  'QAOA recommendation failed': 'Falló la recomendación de QAOA',
  'Simulation settings': 'Ajustes de simulación',
  'These settings affect the optimizer\'s mathematical search. They do not change real holdings or place trades.':
    'Estos ajustes afectan a la búsqueda matemática del optimizador. No modifican posiciones reales ni ejecutan operaciones.',
  'Risk tolerance': 'Tolerancia al riesgo',
  Low: 'Baja',
  Medium: 'Media',
  High: 'Alta',
  'This number is the setting the math uses to balance risk and return. Higher values make the advisor favor less volatile portfolios; lower values let expected return matter more.':
    'Este parámetro equilibra riesgo y rendimiento en el cálculo. Los valores altos favorecen carteras menos volátiles; los bajos dan más importancia al rendimiento esperado.',
  'Maximum swaps': 'Máximo de cambios',
  'Each move sells one stock you hold and buys one you do not. More moves can find additional improvements, but each move runs another search and takes longer.':
    'Cada cambio vende una acción que tienes y compra otra que no tienes. Más cambios pueden encontrar mejoras adicionales, pero cada uno requiere otra búsqueda y más tiempo.',
  'Find improvements': 'Buscar mejoras',
  'Calculating…': 'Calculando…',
  'Leave at least one stock unheld so the advisor has a buy candidate.':
    'Deja al menos una acción fuera de la cartera para que el asesor pueda proponer una compra.',
  'Original portfolio': 'Cartera original',
  'QAOA recommendation': 'Recomendación QAOA',
  'Classical recommendation': 'Recomendación clásica',
  'Portfolio series': 'Series de carteras',
  'Suggested changes': 'Cambios sugeridos',
  'Each card shows the swaps suggested by that method. These are historical model estimates, not predictions or investment advice.':
    'Cada tarjeta muestra los cambios que propone ese método. Son estimaciones basadas en datos históricos, no predicciones ni asesoramiento financiero.',
  'Qiskit constrained QAOA': 'QAOA restringido de Qiskit',
  'Quantum sampling in the valid one-swap subspace': 'Muestreo cuántico en el subespacio válido de un cambio',
  'Classical exact local search': 'Búsqueda local clásica exacta',
  'Enumerates every valid one-swap candidate at each step': 'Evalúa cada cambio válido en cada paso',
  'Expected return': 'Rendimiento esperado',
  'An estimate based on average returns in the selected dataset. It is not a promised outcome.':
    'Estimación basada en el rendimiento medio del conjunto de datos seleccionado. No es un resultado garantizado.',
  'Portfolio risk': 'Riesgo de la cartera',
  'Volatility measured from the selected data. It does not capture every kind of risk or predict future losses.':
    'Volatilidad medida en los datos seleccionados. No representa todos los tipos de riesgo ni predice pérdidas futuras.',
  'Mean-variance utility': 'Utilidad media-varianza',
  'A score that balances estimated return against portfolio variance using the chosen risk-aversion setting.':
    'Puntuación que equilibra el rendimiento estimado y la varianza de la cartera según el nivel de aversión al riesgo elegido.',
  'Current': 'Actual',
  Recommended: 'Recomendada',
  'No improving one-for-one swap was found.': 'No se encontró ningún cambio uno por uno que mejorara la cartera.',
  'MOVE {count}': 'CAMBIO {count}',
  'Sell {ticker}': 'Vender {ticker}',
  'Buy {ticker}': 'Comprar {ticker}',
  Utility: 'Utilidad',
  'was {value}': 'antes {value}',
  'Learn about {title}': 'Más información sobre {title}',
  'Can you explain {title}?': '¿Puedes explicar {title}?',
  '{title} explanation': 'Explicación: {title}',
  '{label} exact value': 'Valor exacto de {label}',
  'Try again': 'Intentar de nuevo',
  '{count} move': '{count} cambio',
  '{count} moves': '{count} cambios',
  'Ask the guide': 'Preguntar al asistente',
  'Ask anything': 'Pregunta lo que quieras',
  'Investing · Quantum mechanics': 'Inversión · Mecánica cuántica',
  'Investing and quantum guide': 'Asistente sobre inversión y mecánica cuántica',
  'Close chat': 'Cerrar chat',
  'Ask a question…': 'Escribe una pregunta…',
  'Ask a question about investing or quantum mechanics': 'Pregunta sobre inversión o mecánica cuántica',
  Send: 'Enviar',
  'Thinking…': 'Pensando…',
  'The assistant could not answer right now. Please try again.':
    'El asistente no puede responder en este momento. Inténtalo de nuevo.',
  'Educational information only—not financial advice.': 'Información educativa; no es asesoramiento financiero.',
  'Close assistant': 'Cerrar asistente',
  'Open investing and quantum assistant': 'Abrir asistente de inversión y mecánica cuántica',
  'Hi! Ask me about investing concepts or quantum mechanics. I’m an educational guide, not a financial adviser.':
    '¡Hola! Pregúntame sobre conceptos de inversión o mecánica cuántica. Soy un asistente educativo, no un asesor financiero.',
  'I can explain investing concepts, but I can’t choose securities or give personal financial advice. This demo compares model portfolios using historical proxy data; past performance and optimizer results do not predict future returns. Consider your goals, time horizon, and ability to absorb losses, and consult a qualified adviser for personal guidance.':
    'Puedo explicar conceptos de inversión, pero no elegir valores ni dar asesoramiento financiero personal. Esta demostración compara carteras modelo con datos históricos de referencia; el rendimiento pasado y los resultados del optimizador no predicen rendimientos futuros. Ten en cuenta tus objetivos, horizonte temporal y capacidad para asumir pérdidas, y consulta con un asesor cualificado para recibir orientación personal.',
  'Diversification means spreading investments across assets that do not all move the same way. It can reduce the effect of a single holding, but it cannot remove market-wide risk or guarantee a profit. Correlation is one way to see how similarly assets have moved in the data.':
    'La diversificación consiste en repartir las inversiones entre activos que no se mueven todos de la misma manera. Puede reducir el efecto de una posición individual, pero no elimina el riesgo general del mercado ni garantiza beneficios. La correlación permite observar cuánto se han movido conjuntamente los activos en los datos.',
  'Correlation describes how two assets have moved together in the measured period: +1 means they moved in lockstep, 0 means no linear relationship, and −1 means they moved in opposite directions. Historical correlation can change and is not a guarantee of future behavior.':
    'La correlación describe cómo se han movido dos activos durante el periodo medido: +1 significa que se movieron al unísono, 0 que no hay relación lineal y −1 que se movieron en direcciones opuestas. La correlación histórica puede cambiar y no garantiza el comportamiento futuro.',
  'Expected return is an estimate based on the average returns in the selected dataset. It is an input to the optimizer, not a promised outcome; estimates can be noisy and actual returns may be very different.':
    'El rendimiento esperado es una estimación basada en el rendimiento medio del conjunto de datos seleccionado. Es un dato de entrada del optimizador, no un resultado prometido; las estimaciones pueden ser imprecisas y el rendimiento real puede ser muy distinto.',
  'Here, risk is represented by volatility: how much returns varied in the data. A higher value means a wider range of historical outcomes, not a complete measure of risk and not a prediction of future losses.':
    'Aquí, el riesgo se representa mediante la volatilidad: cuánto variaron los rendimientos en los datos. Un valor más alto indica un rango más amplio de resultados históricos; no mide todos los riesgos ni predice pérdidas futuras.',
  'The Sharpe ratio compares return above a reference rate with volatility. A higher historical value indicates more return per unit of measured volatility in that sample, but it can be unstable and does not guarantee better future performance.':
    'El ratio de Sharpe compara el rendimiento por encima de una tasa de referencia con la volatilidad. Un valor histórico más alto indica más rendimiento por unidad de volatilidad medida en esa muestra, pero puede ser inestable y no garantiza mejores resultados futuros.',
  'Mean-variance optimization balances estimated return against variance (a measure of volatility). Risk aversion controls how strongly volatility is penalized: increasing it generally favors lower-volatility choices, all else equal. The result depends on the assumptions and input estimates.':
    'La optimización media-varianza equilibra el rendimiento estimado con la varianza (una medida de volatilidad). La aversión al riesgo determina cuánto se penaliza la volatilidad: aumentarla suele favorecer opciones menos volátiles, manteniendo lo demás igual. El resultado depende de los supuestos y las estimaciones de entrada.',
  'QAOA (the Quantum Approximate Optimization Algorithm) encodes a discrete optimization problem into a quantum circuit. It alternates problem-dependent and mixing operations, then samples candidate solutions. In this app, Qiskit simulates the circuit; this is an educational comparison, not evidence that quantum hardware outperforms classical methods.':
    'QAOA (algoritmo cuántico aproximado de optimización) codifica un problema de optimización discreta en un circuito cuántico. Alterna operaciones dependientes del problema y de mezcla, y luego muestrea soluciones candidatas. En esta aplicación, Qiskit simula el circuito; es una comparación educativa, no una prueba de que el hardware cuántico supere a los métodos clásicos.',
  'A qubit is a quantum two-level system. Before measurement it can be in a superposition of the states conventionally called 0 and 1, with measurement probabilities determined by its state. It is not simply a classical bit that is both 0 and 1.':
    'Un cúbit es un sistema cuántico de dos niveles. Antes de medirlo puede estar en una superposición de los estados que llamamos 0 y 1, con probabilidades de medición determinadas por su estado. No es simplemente un bit clásico que sea 0 y 1 a la vez.',
  'Superposition is a quantum state that combines possible measurement outcomes with complex probability amplitudes. A measurement returns one outcome, with probabilities set by those amplitudes. It is one ingredient used by quantum algorithms, not a way to read many answers at once.':
    'La superposición es un estado cuántico que combina posibles resultados de medición mediante amplitudes de probabilidad complejas. Una medición devuelve un resultado, con probabilidades determinadas por esas amplitudes. Es un ingrediente de los algoritmos cuánticos, no una forma de leer muchas respuestas a la vez.',
  'Entanglement is a relationship between quantum systems whose joint state cannot be described as independent states for each part. Measurements can show correlations that have no classical counterpart, but they do not enable faster-than-light communication.':
    'El entrelazamiento es una relación entre sistemas cuánticos cuyo estado conjunto no puede describirse como estados independientes de cada parte. Las mediciones pueden mostrar correlaciones sin equivalente clásico, pero no permiten comunicarse más rápido que la luz.',
  'Quantum mechanics is the framework physicists use to describe matter and light at very small scales. It predicts measurement outcomes probabilistically using a system’s quantum state. Ask me about a specific idea such as qubits, superposition, entanglement, or QAOA.':
    'La mecánica cuántica es el marco que usan los físicos para describir la materia y la luz a escalas muy pequeñas. Predice probabilísticamente los resultados de medición a partir del estado cuántico de un sistema. Pregúntame por conceptos concretos como cúbits, superposición, entrelazamiento o QAOA.',
  'A portfolio is a collection of investments. This advisor compares equal-weight holdings using estimated return and risk, then searches for one-for-one swaps under that model. It is a historical, in-sample educational tool—not individualized financial advice or a forecast.':
    'Una cartera es un conjunto de inversiones. Este asesor compara posiciones con ponderación igual usando el rendimiento y el riesgo estimados, y busca cambios uno por uno según ese modelo. Es una herramienta educativa histórica y dentro de muestra; no ofrece asesoramiento financiero personalizado ni pronósticos.',
  'I can help with general investing and quantum-mechanics concepts, including diversification, correlation, volatility, QAOA, qubits, superposition, and entanglement. Try asking about one of those topics. I can’t provide personal investment recommendations.':
    'Puedo ayudar con conceptos generales de inversión y mecánica cuántica, como diversificación, correlación, volatilidad, QAOA, cúbits, superposición y entrelazamiento. Pregunta sobre alguno de esos temas. No puedo dar recomendaciones de inversión personalizadas.',
  'Information Technology': 'Tecnología de la información',
  'Consumer Defensive': 'Consumo básico',
  'Consumer Cyclical': 'Consumo discrecional',
  'Financial Services': 'Servicios financieros',
  'Health Care': 'Atención sanitaria',
  'Communication Services': 'Servicios de comunicación',
  Industrials: 'Industria',
  Energy: 'Energía',
  Utilities: 'Servicios públicos',
  'Basic Materials': 'Materiales básicos',
  Technology: 'Tecnología',
  Healthcare: 'Atención sanitaria',
}

const french: Record<string, string> = {
  Language: 'Langue',
  'Spanish language': 'Langue espagnole',
  'English language': 'Langue anglaise',
  'French language': 'Langue française',
  'This tool is for educational purposes only and does not constitute investment advice.':
    'Cet outil est fourni à des fins pédagogiques uniquement et ne constitue pas un conseil en investissement.',
  'Past performance does not guarantee future results.':
    'Les performances passées ne garantissent pas les résultats futurs.',
  'Quantum Portfolio Optimization': 'Optimisation quantique de portefeuille',
  'Quantum Optimization · Stock Picking': 'Optimisation quantique · Sélection de titres',
  'Build your portfolio': 'Construisez votre portefeuille',
  'Pick any number of stocks from the MSCI World top-25 proxy. Then compare your basket against QAOA, a classical optimizer, and the equal-weighted market over the historical period.':
    'Choisissez des titres parmi les 25 principales valeurs du proxy MSCI World. Comparez ensuite votre portefeuille à QAOA, à un optimiseur classique et au marché équipondéré sur la période historique.',
  'of {count} stocks selected': 'sur {count} titres sélectionnés',
  'Select all': 'Tout sélectionner',
  Clear: 'Effacer',
  'Select at least one stock to enter the simulation.': 'Sélectionnez au moins un titre pour lancer la simulation.',
  'A one-stock basket is bold — and undiversified.': 'Un portefeuille composé d’un seul titre est audacieux — et non diversifié.',
  '{count}-stock basket ready.': 'Portefeuille de {count} titres prêt.',
  'Run simulation →': 'Lancer la simulation →',
  Risk: 'Risque',
  'Exp. return': 'Rend. attendu',
  Correlations: 'Corrélations',
  'Most correlated: {ticker}': 'Corrélation la plus forte : {ticker}',
  'Least correlated: {ticker}': 'Corrélation la plus faible : {ticker}',
  'corr with your basket: {value}': 'corrélation avec votre portefeuille : {value}',
  'Best performer in this basket': 'Meilleure performance de ce portefeuille',
  'Weakest performer in this basket': 'Performance la plus faible de ce portefeuille',
  'Portfolio value over time': 'Valeur du portefeuille au fil du temps',
  'Each line shows how a portfolio\'s value changed in the historical proxy data, starting from 100. Past performance is not a forecast.':
    'Chaque courbe montre l’évolution de la valeur d’un portefeuille dans les données historiques de référence, à partir de 100. Les performances passées ne préjugent pas des résultats futurs.',
  'Base value 100 · monthly steps': 'Valeur initiale 100 · pas mensuels',
  Pause: 'Pause',
  Replay: 'Rejouer',
  Play: 'Lire',
  Reset: 'Réinitialiser',
  'Timeline scrubber': 'Curseur chronologique',
  Speed: 'Vitesse',
  'Selection strategies': 'Stratégies de sélection',
  'Markowitz and QAOA each select five stocks at 20% apiece. Values update with the playback cursor. Highlighted tickers show each basket\'s best and worst performers at the horizon; results are ordered by final value, highest first.':
    'Markowitz et QAOA sélectionnent chacun cinq titres à 20 % chacun. Les valeurs évoluent avec le curseur de lecture. Les symboles mis en évidence indiquent les meilleures et les moins bonnes performances à l’échéance ; les résultats sont classés par valeur finale décroissante.',
  'Historical proxy data — not investment advice. Optimizer estimates use the same period shown (in-sample); prices remain in local listing currencies.':
    'Données historiques de référence — ceci ne constitue pas un conseil en investissement. Les estimations de l’optimiseur utilisent la période affichée (intra-échantillon) ; les cours restent dans leur devise de cotation locale.',
  'Historical adjusted-close proxy in local listing currencies; not investment advice.':
    'Cours de clôture ajustés historiques de référence, en devises de cotation locales ; ceci ne constitue pas un conseil en investissement.',
  'Portfolio value uses fixed weights applied to normalized adjusted-close series.':
    'La valeur du portefeuille applique des pondérations fixes aux séries de clôtures ajustées normalisées.',
  'historical monthly adjusted closes': 'cours de clôture ajustés mensuels historiques',
  'Your Picks': 'Vos choix',
  'Your picks': 'Vos choix',
  'Your hand-picked basket': 'Votre portefeuille choisi manuellement',
  'Markowitz selection · five stocks · 20% each': 'Sélection Markowitz · cinq titres · 20 % chacun',
  'QAOA unavailable': 'QAOA indisponible',
  'QAOA (loading)': 'QAOA (chargement)',
  'Loading the precomputed Qiskit result': 'Chargement du résultat Qiskit précalculé',
  'Qiskit QAOA · depth {depth} · 20% each': 'QAOA Qiskit · profondeur {depth} · 20 % chacun',
  'Portfolio growth simulator': 'Simulateur de croissance du portefeuille',
  'Your {count}-stock basket against {classical}, QAOA, and the total market over {period}. The QAOA basket is precomputed using the {simulator}.':
    'Votre portefeuille de {count} titres comparé à {classical}, à QAOA et au marché global sur {period}. Le portefeuille QAOA est précalculé avec le {simulator}.',
  '{count} stocks': '{count} titres',
  Period: 'Période',
  Model: 'Modèle',
  Markowitz: 'Markowitz',
  QAOA: 'QAOA',
  offline: 'hors ligne',
  loading: 'chargement',
  'Markowitz (precomputed)': 'Markowitz (précalculé)',
  'Mean-Variance': 'Moyenne-variance',
  'Qiskit Aer matrix-product-state simulator': 'simulateur à état produit matriciel Qiskit Aer',
  Sharpe: 'Sharpe',
  'Mean ratio {value}': 'Ratio moyen {value}',
  '← Change picks': '← Modifier les choix',
  'Top-25 equal weight': 'Top 25 équipondéré',
  'Qiskit QAOA (precomputed)': 'QAOA Qiskit (précalculé)',
  'Precomputed classical mean-variance optimizer': 'Optimiseur classique moyenne-variance précalculé',
  'Equal-weighted top-25 proxy': 'Proxy top 25 équipondéré',
  'Equal-weighted market': 'Marché équipondéré',
  'Equal-weighted market portfolio': 'Portefeuille de marché équipondéré',
  Value: 'Valeur',
  Return: 'Rendement',
  '#{rank} · {count} assets': 'N° {rank} · {count} actifs',
  'Mean feasible ratio': 'Taux moyen de faisabilité',
  'feasible shots': 'échantillons valides',
  leads: 'devance',
  'lags at horizon': 'est en retrait à l’échéance',
  'Mean feasible ratio {ratio} · {percent}% feasible shots':
    'Taux moyen de faisabilité {ratio} · {percent} % d’échantillons valides',
  '{best} leads · {worst} lags at horizon':
    '{best} devance · {worst} est en retrait à l’échéance',
  'Portfolio Advisor': 'Conseiller de portefeuille',
  'Improve your portfolio': 'Améliorez votre portefeuille',
  'Select your current holdings. The algorithm': 'Sélectionnez vos positions actuelles. L’algorithme',
  ' searches for up to three changes that improve your portfolio’s mean-variance score.':
    ' recherche jusqu’à trois changements susceptibles d’améliorer le score moyenne-variance de votre portefeuille.',
  'QAOA scores candidate stock swaps by balancing estimated return and risk. Results are historical, not forecasts or investment advice.':
    'QAOA évalue des échanges de titres en équilibrant rendement estimé et risque. Les résultats sont historiques et ne constituent ni des prévisions ni un conseil en investissement.',
  'Current holdings': 'Positions actuelles',
  'Choose the stocks currently in your portfolio. The app treats every holding as equally weighted.':
    'Choisissez les titres actuellement dans votre portefeuille. L’application attribue le même poids à chaque position.',
  'of {count} stocks held': 'sur {count} titres détenus',
  'Loading the stock universe…': 'Chargement de l’univers des titres…',
  'Could not load stock universe': 'Impossible de charger l’univers des titres',
  'QAOA recommendation failed': 'Échec de la recommandation QAOA',
  'Simulation settings': 'Paramètres de simulation',
  'These settings affect the optimizer\'s mathematical search. They do not change real holdings or place trades.':
    'Ces paramètres influencent la recherche mathématique de l’optimiseur. Ils ne modifient pas vos positions réelles et ne passent aucun ordre.',
  'Risk tolerance': 'Tolérance au risque',
  Low: 'FAIBLE',
  Medium: 'MOYENNE',
  High: 'ÉLEVÉE',
  'This number is the setting the math uses to balance risk and return. Higher values make the advisor favor less volatile portfolios; lower values let expected return matter more.':
    'Ce paramètre équilibre le risque et le rendement dans le calcul. Les valeurs élevées privilégient les portefeuilles moins volatils ; les valeurs faibles accordent plus d’importance au rendement attendu.',
  'Maximum swaps': 'Nombre maximal d’échanges',
  'Each move sells one stock you hold and buys one you do not. More moves can find additional improvements, but each move runs another search and takes longer.':
    'Chaque changement vend un titre détenu et en achète un autre. Des changements supplémentaires peuvent améliorer le résultat, mais chacun nécessite une nouvelle recherche et prend plus de temps.',
  'Find improvements': 'Rechercher des améliorations',
  'Calculating…': 'Calcul en cours…',
  'Leave at least one stock unheld so the advisor has a buy candidate.':
    'Laissez au moins un titre hors du portefeuille afin que le conseiller puisse proposer un achat.',
  'Original portfolio': 'Portefeuille initial',
  'QAOA recommendation': 'Recommandation QAOA',
  'Classical recommendation': 'Recommandation classique',
  'Portfolio series': 'Séries de portefeuilles',
  'Suggested changes': 'Changements suggérés',
  'Each card shows the swaps suggested by that method. These are historical model estimates, not predictions or investment advice.':
    'Chaque carte présente les échanges proposés par cette méthode. Ce sont des estimations fondées sur des données historiques, pas des prévisions ni des conseils financiers.',
  'Qiskit constrained QAOA': 'QAOA contraint de Qiskit',
  'Quantum sampling in the valid one-swap subspace': 'Échantillonnage quantique dans l’espace des échanges valides',
  'Classical exact local search': 'Recherche locale classique exacte',
  'Enumerates every valid one-swap candidate at each step': 'Évalue chaque échange valide à chaque étape',
  'Expected return': 'Rendement attendu',
  'An estimate based on average returns in the selected dataset. It is not a promised outcome.':
    'Estimation fondée sur les rendements moyens du jeu de données sélectionné. Ce n’est pas un résultat garanti.',
  'Portfolio risk': 'Risque du portefeuille',
  'Volatility measured from the selected data. It does not capture every kind of risk or predict future losses.':
    'Volatilité mesurée à partir des données sélectionnées. Elle ne couvre pas tous les risques et ne prédit pas les pertes futures.',
  'Mean-variance utility': 'Utilité moyenne-variance',
  'A score that balances estimated return against portfolio variance using the chosen risk-aversion setting.':
    'Score qui met en balance le rendement estimé et la variance du portefeuille selon le niveau d’aversion au risque choisi.',
  Current: 'Actuel',
  Recommended: 'Recommandé',
  'No improving one-for-one swap was found.': 'Aucun échange unitaire améliorant le portefeuille n’a été trouvé.',
  'MOVE {count}': 'ÉCHANGE {count}',
  'Sell {ticker}': 'Vendre {ticker}',
  'Buy {ticker}': 'Acheter {ticker}',
  Utility: 'Utilité',
  'was {value}': 'valait {value}',
  'Learn about {title}': 'En savoir plus sur {title}',
  'Can you explain {title}?': 'Pouvez-vous expliquer {title} ?',
  '{title} explanation': 'Explication : {title}',
  '{label} exact value': 'Valeur exacte de {label}',
  'Try again': 'Réessayer',
  '{count} move': '{count} changement',
  '{count} moves': '{count} changements',
  'Ask the guide': 'Interroger le guide',
  'Ask anything': 'Posez vos questions',
  'Investing · Quantum mechanics': 'Investissement · Mécanique quantique',
  'Investing and quantum guide': 'Guide sur l’investissement et la mécanique quantique',
  'Close chat': 'Fermer la conversation',
  'Ask a question…': 'Posez une question…',
  'Ask a question about investing or quantum mechanics':
    'Posez une question sur l’investissement ou la mécanique quantique',
  Send: 'Envoyer',
  'Thinking…': 'Réponse en cours…',
  'The assistant could not answer right now. Please try again.':
    'L’assistant ne peut pas répondre pour le moment. Veuillez réessayer.',
  'Educational information only—not financial advice.':
    'Informations pédagogiques uniquement — ceci ne constitue pas un conseil financier.',
  'Close assistant': 'Fermer l’assistant',
  'Open investing and quantum assistant': 'Ouvrir l’assistant investissement et quantique',
  'Hi! Ask me about investing concepts or quantum mechanics. I’m an educational guide, not a financial adviser.':
    'Bonjour ! Posez-moi vos questions sur l’investissement ou la mécanique quantique. Je suis un guide pédagogique, pas un conseiller financier.',
  'I can explain investing concepts, but I can’t choose securities or give personal financial advice. This demo compares model portfolios using historical proxy data; past performance and optimizer results do not predict future returns. Consider your goals, time horizon, and ability to absorb losses, and consult a qualified adviser for personal guidance.':
    'Je peux expliquer des concepts d’investissement, mais pas choisir des titres ni fournir de conseils financiers personnalisés. Cette démonstration compare des portefeuilles modèles à partir de données historiques de référence ; les performances passées et les résultats de l’optimiseur ne prédisent pas les rendements futurs. Tenez compte de vos objectifs, de votre horizon de placement et de votre capacité à subir des pertes, et consultez un conseiller qualifié pour obtenir des conseils personnalisés.',
  'Diversification means spreading investments across assets that do not all move the same way. It can reduce the effect of a single holding, but it cannot remove market-wide risk or guarantee a profit. Correlation is one way to see how similarly assets have moved in the data.':
    'La diversification consiste à répartir les investissements entre des actifs qui n’évoluent pas tous de la même façon. Elle peut réduire l’effet d’une position isolée, mais n’élimine pas le risque de marché et ne garantit aucun bénéfice. La corrélation mesure la façon dont les actifs ont évolué ensemble dans les données.',
  'Correlation describes how two assets have moved together in the measured period: +1 means they moved in lockstep, 0 means no linear relationship, and −1 means they moved in opposite directions. Historical correlation can change and is not a guarantee of future behavior.':
    'La corrélation décrit l’évolution conjointe de deux actifs sur la période étudiée : +1 signifie qu’ils ont évolué de concert, 0 indique l’absence de relation linéaire et −1 signifie qu’ils ont évolué en sens opposés. La corrélation historique peut changer et ne garantit pas les comportements futurs.',
  'Expected return is an estimate based on the average returns in the selected dataset. It is an input to the optimizer, not a promised outcome; estimates can be noisy and actual returns may be very different.':
    'Le rendement attendu est une estimation fondée sur les rendements moyens du jeu de données sélectionné. Il s’agit d’une donnée d’entrée de l’optimiseur, et non d’un résultat garanti ; les estimations peuvent être imprécises et les rendements réels très différents.',
  'Here, risk is represented by volatility: how much returns varied in the data. A higher value means a wider range of historical outcomes, not a complete measure of risk and not a prediction of future losses.':
    'Ici, le risque est représenté par la volatilité, c’est-à-dire la variation des rendements dans les données. Une valeur élevée indique une plus grande dispersion des résultats historiques ; elle ne mesure pas tous les risques et ne prédit pas les pertes futures.',
  'The Sharpe ratio compares return above a reference rate with volatility. A higher historical value indicates more return per unit of measured volatility in that sample, but it can be unstable and does not guarantee better future performance.':
    'Le ratio de Sharpe compare le rendement supérieur à un taux de référence à la volatilité. Une valeur historique élevée indique davantage de rendement par unité de volatilité mesurée dans cet échantillon, mais elle peut être instable et ne garantit pas de meilleures performances futures.',
  'Mean-variance optimization balances estimated return against variance (a measure of volatility). Risk aversion controls how strongly volatility is penalized: increasing it generally favors lower-volatility choices, all else equal. The result depends on the assumptions and input estimates.':
    'L’optimisation moyenne-variance met en balance le rendement estimé et la variance (une mesure de la volatilité). L’aversion au risque détermine l’importance de la pénalisation de la volatilité : l’augmenter favorise généralement les choix moins volatils, toutes choses égales par ailleurs. Le résultat dépend des hypothèses et des estimations utilisées.',
  'QAOA (the Quantum Approximate Optimization Algorithm) encodes a discrete optimization problem into a quantum circuit. It alternates problem-dependent and mixing operations, then samples candidate solutions. In this app, Qiskit simulates the circuit; this is an educational comparison, not evidence that quantum hardware outperforms classical methods.':
    'QAOA (algorithme quantique approximatif d’optimisation) encode un problème d’optimisation discrète dans un circuit quantique. Il alterne des opérations dépendant du problème et des opérations de mélange, puis échantillonne des solutions candidates. Ici, Qiskit simule le circuit ; il s’agit d’une comparaison pédagogique, et non d’une preuve que le matériel quantique surpasse les méthodes classiques.',
  'A qubit is a quantum two-level system. Before measurement it can be in a superposition of the states conventionally called 0 and 1, with measurement probabilities determined by its state. It is not simply a classical bit that is both 0 and 1.':
    'Un qubit est un système quantique à deux niveaux. Avant la mesure, il peut être dans une superposition des états généralement appelés 0 et 1, avec des probabilités de mesure déterminées par son état. Ce n’est pas simplement un bit classique qui vaut à la fois 0 et 1.',
  'Superposition is a quantum state that combines possible measurement outcomes with complex probability amplitudes. A measurement returns one outcome, with probabilities set by those amplitudes. It is one ingredient used by quantum algorithms, not a way to read many answers at once.':
    'La superposition est un état quantique qui combine des résultats de mesure possibles au moyen d’amplitudes de probabilité complexes. Une mesure renvoie un seul résultat, selon les probabilités définies par ces amplitudes. C’est un élément des algorithmes quantiques, pas un moyen de lire plusieurs réponses à la fois.',
  'Entanglement is a relationship between quantum systems whose joint state cannot be described as independent states for each part. Measurements can show correlations that have no classical counterpart, but they do not enable faster-than-light communication.':
    'L’intrication est une relation entre des systèmes quantiques dont l’état conjoint ne peut pas être décrit par des états indépendants pour chaque partie. Les mesures peuvent révéler des corrélations sans équivalent classique, mais elles ne permettent pas de communiquer plus vite que la lumière.',
  'Quantum mechanics is the framework physicists use to describe matter and light at very small scales. It predicts measurement outcomes probabilistically using a system’s quantum state. Ask me about a specific idea such as qubits, superposition, entanglement, or QAOA.':
    'La mécanique quantique est le cadre utilisé par les physiciens pour décrire la matière et la lumière à très petite échelle. Elle prédit les résultats de mesure de façon probabiliste à partir de l’état quantique d’un système. Posez-moi une question sur les qubits, la superposition, l’intrication ou QAOA.',
  'A portfolio is a collection of investments. This advisor compares equal-weight holdings using estimated return and risk, then searches for one-for-one swaps under that model. It is a historical, in-sample educational tool—not individualized financial advice or a forecast.':
    'Un portefeuille est un ensemble de placements. Ce conseiller compare des positions équipondérées selon le rendement et le risque estimés, puis recherche des échanges un pour un selon ce modèle. Il s’agit d’un outil pédagogique historique intra-échantillon, et non d’un conseil financier personnalisé ou d’une prévision.',
  'I can help with general investing and quantum-mechanics concepts, including diversification, correlation, volatility, QAOA, qubits, superposition, and entanglement. Try asking about one of those topics. I can’t provide personal investment recommendations.':
    'Je peux vous renseigner sur des notions générales d’investissement et de mécanique quantique, notamment la diversification, la corrélation, la volatilité, QAOA, les qubits, la superposition et l’intrication. Posez une question sur l’un de ces sujets. Je ne peux pas fournir de recommandations d’investissement personnalisées.',
  'Information Technology': 'Technologies de l’information',
  'Consumer Defensive': 'Biens de consommation de base',
  'Consumer Cyclical': 'Biens de consommation cycliques',
  'Financial Services': 'Services financiers',
  'Health Care': 'Santé',
  'Communication Services': 'Services de communication',
  Industrials: 'Industrie',
  Energy: 'Énergie',
  Utilities: 'Services aux collectivités',
  'Basic Materials': 'Matériaux de base',
  Technology: 'Technologie',
  Healthcare: 'Santé',
}

interface LocaleContextValue {
  language: Language
  setLanguage: (language: Language) => void
  t: (text: string, values?: Record<string, string | number>) => string
}

const LocaleContext = createContext<LocaleContextValue | null>(null)

function getInitialLanguage(): Language {
  const savedLanguage = window.localStorage.getItem('quantum-portfolio-language')
  return savedLanguage === 'en' || savedLanguage === 'fr' ? savedLanguage : 'es'
}

export function LocaleProvider({ children }: PropsWithChildren) {
  const [language, setLanguage] = useState<Language>(getInitialLanguage)

  useEffect(() => {
    window.localStorage.setItem('quantum-portfolio-language', language)
    document.documentElement.lang = language
    document.title = language === 'es'
      ? 'Optimización de carteras cuánticas'
      : language === 'fr'
        ? 'Optimisation quantique de portefeuille'
        : 'Quantum Portfolio Optimization'
  }, [language])

  const value = useMemo<LocaleContextValue>(() => ({
    language,
    setLanguage,
    t: (text, values = {}) => {
      const localized = language === 'es'
        ? spanish[text] ?? text
        : language === 'fr'
          ? french[text] ?? text
          : text
      return Object.entries(values).reduce(
        (result, [key, replacement]) => result.replaceAll(`{${key}}`, String(replacement)),
        localized,
      )
    },
  }), [language])

  return <LocaleContext.Provider value={value}>{children}</LocaleContext.Provider>
}

export function useLocale(): LocaleContextValue {
  const context = useContext(LocaleContext)
  if (!context) throw new Error('useLocale must be used within LocaleProvider')
  return context
}
