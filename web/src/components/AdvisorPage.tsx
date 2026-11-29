import { useEffect, useMemo, useRef, useState } from 'react'
import { simulationDatasets } from '../data/simulations'
import { getAdvisorRecommendation, getUniverse } from '../api'
import { usePlayback } from '../usePlayback'
import type {
  AdvisorPlan,
  AdvisorResponse,
  CorrelationSummary,
  Portfolio,
  StockMeta,
  UniverseResponse,
} from '../types'
import { PortfolioChart } from './PortfolioChart'
import { Controls } from './Controls'
import { StockCard } from './StockCard'
import { HelpTip } from './HelpTip'
import { useLocale } from '../locale'

const ADVISOR_DATASET = 'msci_top25'

function correlation(
  universe: UniverseResponse,
  first: number,
  second: number,
): number {
  const denominator = universe.risks[first] * universe.risks[second]
  if (denominator <= 1e-12) return 0
  return universe.covariance_matrix[first][second] / denominator
}

function makeCorrelationSummary(
  universe: UniverseResponse,
): Record<string, CorrelationSummary> {
  return Object.fromEntries(
    universe.stocks.map((stock, index) => {
      const peers = universe.tickers
        .map((ticker, peerIndex) => ({ ticker, peerIndex }))
        .filter(({ peerIndex }) => peerIndex !== index)
        .map(({ ticker, peerIndex }) => ({
          ticker,
          value: correlation(universe, index, peerIndex),
        }))
      const least = peers.reduce((best, item) => item.value < best.value ? item : best)
      const most = peers.reduce((best, item) => item.value > best.value ? item : best)
      return [
        stock.ticker,
        {
          avg: peers.reduce((sum, item) => sum + item.value, 0) / peers.length,
          min_ticker: least.ticker,
          min_corr: least.value,
          max_ticker: most.ticker,
          max_corr: most.value,
        },
      ]
    }),
  )
}

function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`
}

type ParameterLevel = 'low' | 'medium' | 'high'

const formatRiskAversion = (value: number) => value.toFixed(1)
const formatSwapCount = (value: number) => String(value)

function matchesStep(value: number, min: number, step: number): boolean {
  const stepsFromMin = (value - min) / step
  return Math.abs(stepsFromMin - Math.round(stepsFromMin)) < 1e-8
}

function AdvisorParameterControl({
  id,
  label,
  value,
  min,
  max,
  step,
  level,
  help,
  riskTolerance = false,
  formatValue = (number) => String(number),
  onChange,
}: {
  id: string
  label: string
  value: number
  min: number
  max: number
  step: number
  level: ParameterLevel
  help: string
  riskTolerance?: boolean
  formatValue?: (value: number) => string
  onChange: (value: number) => void
}) {
  const { t } = useLocale()
  const [textValue, setTextValue] = useState(formatValue(value))

  useEffect(() => {
    setTextValue(formatValue(value))
  }, [formatValue, value])

  const commitTextValue = () => {
    const parsed = Number(textValue)
    if (
      textValue.trim() === ''
      || !Number.isFinite(parsed)
      || parsed < min
      || parsed > max
      || !matchesStep(parsed, min, step)
    ) {
      setTextValue(formatValue(value))
      return
    }
    onChange(parsed)
    setTextValue(formatValue(parsed))
  }

  return (
    <div
      className={`advisor-parameter level-${level}${riskTolerance ? ' advisor-parameter-risk-tolerance' : ''}`}
    >
      <div className="advisor-parameter-head">
        <label htmlFor={`${id}-slider`}>{t(label)}</label>
        <span className={`advisor-level advisor-level-${level}`}>
          {t(level[0].toUpperCase() + level.slice(1))}
        </span>
        <HelpTip title={label} description={help} />
      </div>
      <div className="advisor-parameter-inputs">
        <input
          id={`${id}-slider`}
          className="advisor-range"
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(event) => onChange(Number(event.target.value))}
        />
        <input
          className="advisor-number-input mono"
          type="number"
          min={min}
          max={max}
          step={step}
          value={textValue}
          aria-label={t('{label} exact value', { label: t(label) })}
          onChange={(event) => {
            const next = event.target.value
            setTextValue(next)
            const parsed = Number(next)
            if (
              next.trim() !== ''
              && Number.isFinite(parsed)
              && parsed >= min
              && parsed <= max
              && matchesStep(parsed, min, step)
            ) {
              onChange(parsed)
            }
          }}
          onBlur={commitTextValue}
        />
      </div>
      <div className="advisor-parameter-scale muted">
        <span>{formatValue(min)}</span>
        <span>{formatValue(max)}</span>
      </div>
    </div>
  )
}

function Metric({
  label,
  value,
  note,
}: {
  label: string
  value: string
  note: string
}) {
  const { t } = useLocale()
  const descriptions: Record<string, string> = {
    'Expected return':
      'An estimate based on average returns in the selected dataset. It is not a promised outcome.',
    'Portfolio risk':
      'Volatility measured from the selected data. It does not capture every kind of risk or predict future losses.',
    'Mean-variance utility':
      'A score that balances estimated return against portfolio variance using the chosen risk-aversion setting.',
  }
  const compactLabels: Record<string, string> = {
    'Expected return': 'Exp. return',
    'Portfolio risk': 'Risk',
    'Mean-variance utility': 'Utility',
  }

  return (
    <div className="advisor-metric">
      <span className="metric-label muted advisor-metric-label">
        <span className="advisor-metric-label-text">{t(compactLabels[label] ?? label)}</span>
        <HelpTip title={label} description={descriptions[label]} />
      </span>
      <strong className="advisor-metric-value mono">{value}</strong>
      <span className="advisor-metric-note muted">{note}</span>
    </div>
  )
}

function PlanCard({
  title,
  plan,
  quantum,
}: {
  title: string
  plan: AdvisorPlan
  quantum: boolean
}) {
  const { t } = useLocale()
  return (
    <article className={`advisor-plan ${quantum ? 'quantum' : 'classical'}`}>
      <header className="advisor-plan-head">
        <div className="advisor-plan-title">
          <h3>{t(title)}</h3>
          {quantum && (
            <HelpTip
              title="QAOA"
              description="QAOA scores candidate stock swaps by balancing estimated return and risk. Results are historical, not forecasts or investment advice."
            />
          )}
        </div>
        <span className="badge">
          {t(plan.swaps.length === 1 ? '{count} move' : '{count} moves', {
            count: plan.swaps.length,
          })}
        </span>
      </header>

      {plan.swaps.length === 0 ? (
        <p className="muted advisor-no-moves">
          {t('No improving one-for-one swap was found.')}
        </p>
      ) : (
        <div className="advisor-swap-list">
          {plan.swaps.map((swap, index) => (
            <article
              className="advisor-swap-card"
              key={`${swap.sell_ticker}-${swap.buy_ticker}`}
            >
              <div className="advisor-step mono">{t('MOVE {count}', { count: index + 1 })}</div>
              <div className="advisor-trade">
                <span className="advisor-trade-action">
                  <span className="advisor-trade-icon sell" aria-hidden="true">−</span>
                  <strong>{t('Sell {ticker}', { ticker: swap.sell_ticker })}</strong>
                </span>
                <span className="advisor-arrow" aria-hidden>→</span>
                <span className="advisor-trade-action">
                  <span className="advisor-trade-icon buy" aria-hidden="true">+</span>
                  <strong>{t('Buy {ticker}', { ticker: swap.buy_ticker })}</strong>
                </span>
              </div>
              <p className="muted">
                {t('Utility')} {swap.utility_before.toFixed(4)} → {swap.utility_after.toFixed(4)}
              </p>
            </article>
          ))}
        </div>
      )}

      <div className="advisor-metrics">
        <Metric
          label="Expected return"
          value={formatPercent(plan.after.expected_return)}
          note={t('was {value}', { value: formatPercent(plan.before.expected_return) })}
        />
        <Metric
          label="Portfolio risk"
          value={formatPercent(plan.after.risk)}
          note={t('was {value}', { value: formatPercent(plan.before.risk) })}
        />
        <Metric
          label="Mean-variance utility"
          value={plan.after.utility.toFixed(4)}
          note={t('was {value}', { value: plan.before.utility.toFixed(4) })}
        />
      </div>

      <div className="advisor-baskets">
        <div>
          <span className="metric-label muted">{t('Current')}</span>
          <div className="chips">
            {plan.current_tickers.map((ticker) => (
              <span className="ticker" key={ticker}>{ticker}</span>
            ))}
          </div>
        </div>
        <span className="advisor-arrow" aria-hidden>→</span>
        <div>
          <span className="metric-label muted">{t('Recommended')}</span>
          <div className="chips">
            {plan.recommended_tickers.map((ticker) => (
              <span className="ticker best" key={ticker}>{ticker}</span>
            ))}
          </div>
        </div>
      </div>
    </article>
  )
}

export function AdvisorPage() {
  const { t } = useLocale()
  const [universe, setUniverse] = useState<UniverseResponse | null>(null)
  const [holdings, setHoldings] = useState<string[]>([])
  const [maxSwaps, setMaxSwaps] = useState<1 | 2 | 3>(2)
  const [riskAversion, setRiskAversion] = useState(1.0)
  const [recommendation, setRecommendation] = useState<AdvisorResponse | null>(null)
  const [loadingUniverse, setLoadingUniverse] = useState(true)
  const [calculating, setCalculating] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const comparisonPanelRef = useRef<HTMLElement | null>(null)
  const advisorTimeline = simulationDatasets[ADVISOR_DATASET].timeline
  const maxStep = advisorTimeline.length - 1
  const { step, playing, speed, setSpeed, toggle, reset, seek } = usePlayback(maxStep, 2)

  useEffect(() => {
    let cancelled = false
    setUniverse(null)
    setRecommendation(null)
    setError(null)
    setLoadingUniverse(true)
    getUniverse(ADVISOR_DATASET)
      .then((result) => {
        if (cancelled) return
        setUniverse(result)
        setHoldings(result.tickers.slice(0, 5))
      })
      .catch((cause: unknown) => {
        if (!cancelled) {
          setError(cause instanceof Error ? cause.message : 'Could not load stock universe')
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingUniverse(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (recommendation) {
      comparisonPanelRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }, [recommendation])

  const selected = useMemo(() => new Set(holdings), [holdings])
  const correlationSummary = useMemo(
    () => universe ? makeCorrelationSummary(universe) : {},
    [universe],
  )
  const historyPortfolios = useMemo<Portfolio[]>(() => {
    if (!recommendation) return []
    const data = simulationDatasets[ADVISOR_DATASET]
    const definitions = [
      {
        id: 'original',
        name: t('Original portfolio'),
        color: '#fbbf24',
        tickers: recommendation.qaoa.current_tickers,
      },
      {
        id: 'qaoa',
        name: t('QAOA recommendation'),
        color: '#8b7cf7',
        tickers: recommendation.qaoa.recommended_tickers,
      },
      {
        id: 'classical',
        name: t('Classical recommendation'),
        color: '#2dd4bf',
        tickers: recommendation.classical.recommended_tickers,
      },
    ]

    return definitions.map((portfolio) => ({
      ...portfolio,
      description: portfolio.name,
      n_assets: portfolio.tickers.length,
      values: data.timeline.map((_, month) =>
        portfolio.tickers.reduce(
          (sum, ticker) => sum + data.stock_series[ticker][month],
          0,
        ) / portfolio.tickers.length,
      ),
    }))
  }, [recommendation, t])
  const historyDomain = useMemo<[number, number]>(() => {
    const values = historyPortfolios.flatMap((portfolio) => portfolio.values)
    const min = Math.min(...values, 100)
    const max = Math.max(...values, 100)
    return [Math.floor(min / 25) * 25, Math.ceil(max / 25) * 25]
  }, [historyPortfolios])

  const basketCorrelation = (ticker: string): number | null => {
    if (!universe) return null
    const peers = holdings.filter((held) => held !== ticker)
    if (peers.length === 0) return null
    const index = universe.tickers.indexOf(ticker)
    return peers.reduce(
      (sum, peer) => sum + correlation(universe, index, universe.tickers.indexOf(peer)),
      0,
    ) / peers.length
  }

  const toggleHolding = (ticker: string) => {
    setRecommendation(null)
    setError(null)
    setHoldings((current) => current.includes(ticker)
      ? current.filter((held) => held !== ticker)
      : [...current, ticker])
  }

  const replaceHoldings = (next: string[]) => {
    setHoldings(next)
    setRecommendation(null)
    setError(null)
  }

  const requestRecommendation = async () => {
    const requestStartedAt = performance.now()
    setCalculating(true)
    setError(null)
    setRecommendation(null)
    try {
      const result = await getAdvisorRecommendation(
        ADVISOR_DATASET,
        holdings,
        maxSwaps,
        riskAversion,
      )
      if (result.cache_hit) {
        const remainingDelay = 2000 - (performance.now() - requestStartedAt)
        if (remainingDelay > 0) {
          await new Promise<void>((resolve) => window.setTimeout(resolve, remainingDelay))
        }
      }
      setRecommendation(result)
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : 'QAOA recommendation failed')
    } finally {
      setCalculating(false)
    }
  }

  const tryAgain = () => {
    setRecommendation(null)
    setError(null)
    reset()
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const noBuyCandidates = !!universe && holdings.length === universe.tickers.length

  return (
    <div className="app advisor-page">
      <header className="hero">
        <div className="hero-kicker mono">{t('Portfolio Advisor')}</div>
        <h1>{t('Improve your portfolio')}</h1>
        <p className="hero-sub">
          {t('Select your current holdings. The algorithm')} QAOA
          <HelpTip
            title="QAOA"
            description="QAOA scores candidate stock swaps by balancing estimated return and risk. Results are historical, not forecasts or investment advice."
          />
          {t(' searches for up to three changes that improve your portfolio’s mean-variance score.')}
        </p>
      </header>

      {!recommendation && (
        <section className="panel advisor-input-panel">
          <div className="section-head">
            <h2 className="advisor-section-title">
              {t('Current holdings')}
              <HelpTip
                title="Current holdings"
                description="Choose the stocks currently in your portfolio. The app treats every holding as equally weighted."
              />
            </h2>
          </div>

          {universe && (
            <div className="picker-toolbar">
              <div>
                <strong>{holdings.length}</strong>
                <span className="muted"> {t('of {count} stocks held', { count: universe.stocks.length })}</span>
              </div>
              <div className="picker-actions">
                <button
                  type="button"
                  className="btn"
                  onClick={() => replaceHoldings(universe.tickers)}
                  disabled={holdings.length === universe.tickers.length}
                >
                  {t('Select all')}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => replaceHoldings([])}
                  disabled={holdings.length === 0}
                >
                  {t('Clear')}
                </button>
              </div>
            </div>
          )}

          {loadingUniverse && <p className="muted">{t('Loading the stock universe…')}</p>}
          {error && <div className="advisor-error" role="alert">{t(error)}</div>}

          {universe && (
            <>
              <div className="stock-grid">
                {universe.stocks.map((stock: StockMeta) => (
                  <StockCard
                    key={stock.ticker}
                    stock={stock}
                    corr={correlationSummary[stock.ticker]}
                    selected={selected.has(stock.ticker)}
                    basketCorr={basketCorrelation(stock.ticker)}
                    onToggle={() => toggleHolding(stock.ticker)}
                  />
                ))}
              </div>

              <div className="advisor-control-row">
                <section className="advisor-settings" aria-labelledby="advisor-settings-title">
                  <div className="advisor-settings-heading">
                    <h3 id="advisor-settings-title" className="advisor-section-title">
                      {t('Simulation settings')}
                      <HelpTip
                        title="Simulation settings"
                        description="These settings affect the optimizer's mathematical search. They do not change real holdings or place trades."
                      />
                    </h3>
                  </div>
                  <div className="advisor-parameter-grid">
                    <AdvisorParameterControl
                      id="risk-tolerance"
                      label="Risk tolerance"
                      value={riskAversion}
                      min={0.1}
                      max={5}
                      step={0.1}
                      level={
                        riskAversion <= 1
                          ? 'high'
                          : riskAversion <= 2.5
                            ? 'medium'
                            : 'low'
                      }
                      formatValue={formatRiskAversion}
                      riskTolerance
                      help="This number is the setting the math uses to balance risk and return. Higher values make the advisor favor less volatile portfolios; lower values let expected return matter more."
                      onChange={(value) => {
                        setRiskAversion(value)
                        setRecommendation(null)
                        setError(null)
                      }}
                    />
                    <AdvisorParameterControl
                      id="maximum-swaps"
                      label="Maximum swaps"
                      value={maxSwaps}
                      min={1}
                      max={3}
                      step={1}
                      level={
                        maxSwaps === 1 ? 'low' : maxSwaps === 2 ? 'medium' : 'high'
                      }
                      help="Each move sells one stock you hold and buys one you do not. More moves can find additional improvements, but each move runs another search and takes longer."
                      formatValue={formatSwapCount}
                      onChange={(value) => {
                        if (value !== 1 && value !== 2 && value !== 3) return
                        setMaxSwaps(value)
                        setRecommendation(null)
                        setError(null)
                      }}
                    />
                  </div>
                </section>
                <div className="advisor-actions picker-cta">
                  <button
                    type="button"
                    className={`btn btn-primary btn-lg advisor-calculate-button${calculating ? ' is-loading' : ''}`}
                    onClick={requestRecommendation}
                    aria-busy={calculating}
                    disabled={
                      loadingUniverse || calculating || holdings.length === 0 || noBuyCandidates
                    }
                  >
                    {calculating && <span className="advisor-spinner" aria-hidden="true" />}
                    <span>{t(calculating ? 'Calculating…' : 'Find improvements')}</span>
                  </button>
                </div>
              </div>
              {noBuyCandidates && (
                <p className="muted advisor-hint">
                  {t('Leave at least one stock unheld so the advisor has a buy candidate.')}
                </p>
              )}
            </>
          )}
        </section>
      )}

      {recommendation && (
        <section
          ref={comparisonPanelRef}
          className="panel advisor-results"
        >
          <div className="section-head">
            <h2 className="advisor-section-title">
              {t('Suggested changes')}
              <HelpTip
                title="Suggested changes"
                description="Each card shows the swaps suggested by that method. These are historical model estimates, not predictions or investment advice."
              />
            </h2>
          </div>
          <div className="advisor-comparison">
            <PlanCard
              title="Qiskit constrained QAOA"
              plan={recommendation.qaoa}
              quantum
            />
            <PlanCard
              title="Classical exact local search"
              plan={recommendation.classical}
              quantum={false}
            />
          </div>
        </section>
      )}

      {recommendation && (
        <section className="panel advisor-history-panel">
          <PortfolioChart
            timeline={advisorTimeline}
            portfolios={historyPortfolios}
            step={step}
            yDomain={historyDomain}
          />
          <Controls
            playing={playing}
            step={step}
            maxStep={maxStep}
            speed={speed}
            onToggle={toggle}
            onReset={reset}
            onSeek={seek}
            onSpeedChange={setSpeed}
            currentLabel={advisorTimeline[Math.min(Math.floor(step), maxStep)]}
          />
          <ul className="advisor-history-legend" aria-label={t('Portfolio series')}>
            {historyPortfolios.map((portfolio) => (
              <li className="advisor-history-legend-item" key={portfolio.id}>
                <div className="advisor-history-legend-label">
                  <span
                    className="advisor-history-line"
                    style={{ backgroundColor: portfolio.color }}
                    aria-hidden="true"
                  />
                  <strong>{portfolio.name}</strong>
                </div>
                <span className="advisor-history-tickers mono">
                  {portfolio.tickers.join(' · ')}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}

      {recommendation && (
        <div className="advisor-retry-actions">
          <button type="button" className="btn btn-primary btn-lg" onClick={tryAgain}>
            {t('Try again')}
          </button>
        </div>
      )}

    </div>
  )
}
