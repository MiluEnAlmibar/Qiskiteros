import { useEffect, useMemo, useState } from 'react'
import { getAdvisorRecommendation, getUniverse } from '../api'
import type {
  AdvisorPlan,
  AdvisorResponse,
  CorrelationSummary,
  DatasetId,
  StockMeta,
  UniverseResponse,
} from '../types'
import { DatasetSelector } from './DatasetSelector'
import { StockCard } from './StockCard'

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

function Metric({
  label,
  value,
  note,
}: {
  label: string
  value: string
  note: string
}) {
  return (
    <div className="advisor-metric">
      <span className="metric-label muted">{label}</span>
      <strong className="advisor-metric-value mono">{value}</strong>
      <span className="advisor-metric-note muted">{note}</span>
    </div>
  )
}

function PlanCard({
  title,
  subtitle,
  plan,
  quantum,
}: {
  title: string
  subtitle: string
  plan: AdvisorPlan
  quantum: boolean
}) {
  return (
    <article className={`advisor-plan ${quantum ? 'quantum' : 'classical'}`}>
      <header className="advisor-plan-head">
        <div>
          <h3>{title}</h3>
          <p className="muted">{subtitle}</p>
        </div>
        <span className="badge">{plan.swaps.length} move{plan.swaps.length === 1 ? '' : 's'}</span>
      </header>

      <div className="advisor-metrics">
        <Metric
          label="Expected return"
          value={formatPercent(plan.after.expected_return)}
          note={`was ${formatPercent(plan.before.expected_return)}`}
        />
        <Metric
          label="Portfolio risk"
          value={formatPercent(plan.after.risk)}
          note={`was ${formatPercent(plan.before.risk)}`}
        />
        <Metric
          label="Mean-variance utility"
          value={plan.after.utility.toFixed(4)}
          note={`was ${plan.before.utility.toFixed(4)}`}
        />
      </div>

      <div className="advisor-baskets">
        <div>
          <span className="metric-label muted">Current</span>
          <div className="chips">
            {plan.current_tickers.map((ticker) => (
              <span className="ticker" key={ticker}>{ticker}</span>
            ))}
          </div>
        </div>
        <span className="advisor-arrow" aria-hidden>→</span>
        <div>
          <span className="metric-label muted">Recommended</span>
          <div className="chips">
            {plan.recommended_tickers.map((ticker) => (
              <span className="ticker best" key={ticker}>{ticker}</span>
            ))}
          </div>
        </div>
      </div>

      {plan.swaps.length === 0 ? (
        <p className="muted advisor-no-moves">
          No improving one-for-one swap was found.
        </p>
      ) : (
        <div className="advisor-swap-list">
          {plan.swaps.map((swap, index) => (
            <article
              className="advisor-swap-card"
              key={`${swap.sell_ticker}-${swap.buy_ticker}`}
            >
              <div className="advisor-step mono">MOVE {index + 1}</div>
              <div>
                <strong>Sell {swap.sell_ticker}</strong>
                <span className="advisor-arrow" aria-hidden>→</span>
                <strong>Buy {swap.buy_ticker}</strong>
              </div>
              <p className="muted">
                Utility {swap.utility_before.toFixed(4)} → {swap.utility_after.toFixed(4)}
                {quantum && swap.depth !== null && (
                  <>
                    {' · '}QAOA depth {swap.depth}
                    {' · '}best-swap score {((swap.local_optimum_ratio ?? 0) * 100).toFixed(0)}%
                    {' · '}{((swap.valid_fraction ?? 0) * 100).toFixed(0)}% feasible shots
                  </>
                )}
              </p>
            </article>
          ))}
        </div>
      )}
    </article>
  )
}

export function AdvisorPage() {
  const [datasetId, setDatasetId] = useState<DatasetId>('msci_top25')
  const [universe, setUniverse] = useState<UniverseResponse | null>(null)
  const [holdings, setHoldings] = useState<string[]>([])
  const [maxSwaps, setMaxSwaps] = useState<1 | 2>(2)
  const [recommendation, setRecommendation] = useState<AdvisorResponse | null>(null)
  const [loadingUniverse, setLoadingUniverse] = useState(true)
  const [calculating, setCalculating] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    setUniverse(null)
    setRecommendation(null)
    setError(null)
    setLoadingUniverse(true)
    getUniverse(datasetId)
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
  }, [datasetId])

  const selected = useMemo(() => new Set(holdings), [holdings])
  const correlationSummary = useMemo(
    () => universe ? makeCorrelationSummary(universe) : {},
    [universe],
  )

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
    setCalculating(true)
    setError(null)
    setRecommendation(null)
    try {
      const result = await getAdvisorRecommendation(datasetId, holdings, maxSwaps)
      setRecommendation(result)
    } catch (cause: unknown) {
      setError(cause instanceof Error ? cause.message : 'QAOA recommendation failed')
    } finally {
      setCalculating(false)
    }
  }

  const changeDataset = (next: DatasetId) => {
    if (next === datasetId) return
    setDatasetId(next)
    setHoldings([])
    setRecommendation(null)
    setError(null)
  }

  const noBuyCandidates = !!universe && holdings.length === universe.tickers.length

  return (
    <div className="app advisor-page">
      <header className="hero">
        <div className="hero-kicker mono">Qiskit QAOA · Portfolio Advisor</div>
        <h1>Improve the portfolio you already own</h1>
        <p className="hero-sub">
          Select your current holdings. QAOA searches for up to two one-for-one swaps
          that improve the equal-weight mean-variance score.
        </p>
        <DatasetSelector value={datasetId} onChange={changeDataset} />
      </header>

      <section className="panel advisor-input-panel">
        <div className="section-head">
          <h2>Current holdings</h2>
          <p className="muted">
            Holdings are assumed to have equal weights. Candidates come from the selected dataset.
          </p>
        </div>

        {universe && (
          <div className="picker-toolbar">
            <div>
              <strong>{holdings.length}</strong>
              <span className="muted"> of {universe.stocks.length} stocks held</span>
            </div>
            <div className="picker-actions">
              <button
                type="button"
                className="btn"
                onClick={() => replaceHoldings(universe.tickers)}
                disabled={holdings.length === universe.tickers.length}
              >
                Select all
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => replaceHoldings([])}
                disabled={holdings.length === 0}
              >
                Clear
              </button>
            </div>
          </div>
        )}

        {loadingUniverse && <p className="muted">Loading the stock universe…</p>}
        {error && <div className="advisor-error" role="alert">{error}</div>}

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

            <div className="advisor-actions picker-cta">
              <div>
                <strong>How many swaps should QAOA try?</strong>
                <div className="advisor-swap-options" role="group" aria-label="Maximum swaps">
                  {([1, 2] as const).map((count) => (
                    <button
                      type="button"
                      key={count}
                      className="btn"
                      aria-pressed={maxSwaps === count}
                      onClick={() => {
                        setMaxSwaps(count)
                        setRecommendation(null)
                        setError(null)
                      }}
                    >
                      Up to {count}
                    </button>
                  ))}
                </div>
                <p className="muted advisor-hint">
                  Each move sells one held stock and buys one unheld stock.
                </p>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-lg"
                onClick={requestRecommendation}
                disabled={
                  loadingUniverse || calculating || holdings.length === 0 || noBuyCandidates
                }
              >
                {calculating ? 'Running QAOA…' : 'Find improvements'}
              </button>
            </div>
            {noBuyCandidates && (
              <p className="muted advisor-hint">
                Leave at least one stock unheld so the advisor has a buy candidate.
              </p>
            )}
          </>
        )}
      </section>

      {recommendation && (
        <section className="panel advisor-results">
          <div className="section-head">
            <h2>Algorithm comparison</h2>
            <p className="muted">
              Both methods start from the same holdings, use equal allocations and the
              same mean-variance objective, and make up to {maxSwaps} sequential swaps.
            </p>
          </div>
          <div className="advisor-comparison">
            <PlanCard
              title="Qiskit constrained QAOA"
              subtitle="Quantum sampling in the valid one-swap subspace"
              plan={recommendation.qaoa}
              quantum
            />
            <PlanCard
              title="Classical exact local search"
              subtitle="Enumerates every valid one-swap candidate at each step"
              plan={recommendation.classical}
              quantum={false}
            />
          </div>
        </section>
      )}

      <section className="advisor-explainer">
        <div className="section-head">
          <h2>How the quantum search works</h2>
          <p className="muted">
            It is still QAOA: each layer applies a cost-dependent phase followed by a
            mixer, with Qiskit optimizing the angles. The adaptation is its initial
            state and mixer. There is one qubit per dataset stock: a 1 on a held stock
            means “sell it”; a 1 on an unheld stock means “buy it.” The initial state
            is a product of two W states, one over each group, so each group starts
            with exactly one 1. XY exchanges move that 1 within its group without
            changing the number of 1s. Therefore every measured sample has exactly
            one sale and one purchase. The cost scores the resulting equal-weight
            portfolio; the second move uses a fresh QAOA run on the updated holdings.
          </p>
        </div>
        <p className="muted advisor-disclaimer">
          The QAOA “best-swap score” compares its best sample with the exact best
          single swap. Both methods use in-sample dataset statistics; neither is
          investment advice. The two-move search is sequential and does not guarantee
          the globally best pair of simultaneous swaps.
        </p>
      </section>
    </div>
  )
}
