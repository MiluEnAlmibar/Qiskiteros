import { useEffect, useMemo, useState } from 'react'
import simulation from './data/simulation.json'
import msciTop10Simulation from './data/simulation_msci_top10.json'
import msciTop25Simulation from './data/simulation_msci_top25.json'
import type {
  DatasetId,
  OptimizeResponse,
  Portfolio,
  QAOAResponse,
  Simulation,
} from './types'
import { optimizeMarkowitz, optimizeQaoa } from './api'
import { usePlayback } from './usePlayback'
import { StockPicker } from './components/StockPicker'
import { DatasetSelector } from './components/DatasetSelector'
import { PortfolioChart } from './components/PortfolioChart'
import { Controls } from './components/Controls'
import { PortfolioCards } from './components/PortfolioCards'
import { AdvisorPage } from './components/AdvisorPage'
import './App.css'

const datasets: Record<DatasetId, Simulation> = {
  synthetic: simulation as unknown as Simulation,
  msci_top10: msciTop10Simulation as unknown as Simulation,
  msci_top25: msciTop25Simulation as unknown as Simulation,
}

function weightedValues(
  data: Simulation,
  tickers: string[],
  weights: Record<string, number>,
): number[] {
  const n = data.timeline.length
  return Array.from({ length: n }, (_, t) =>
    tickers.reduce(
      (acc, ticker) => acc + (weights[ticker] ?? 0) * data.stock_series[ticker][t],
      0,
    ),
  )
}

function equalWeightedValues(data: Simulation, picks: string[]): number[] {
  const n = data.timeline.length
  if (picks.length === 0) return Array.from({ length: n }, () => 100)
  return Array.from({ length: n }, (_, t) => {
    const sum = picks.reduce((acc, ticker) => acc + data.stock_series[ticker][t], 0)
    return sum / picks.length
  })
}

function summarize(data: Simulation, portfolios: Portfolio[]) {
  return Object.fromEntries(
    portfolios.map((p) => {
      const start = p.values[0]
      const end = p.values[p.values.length - 1]
      const rets = p.tickers.map((t) => ({
        ticker: t,
        r: data.stock_series[t][data.stock_series[t].length - 1],
      }))
      rets.sort((a, b) => b.r - a.r)
      return [
        p.id,
        {
          final_value: end,
          total_return_pct: Math.round((end - start) * 100) / 100,
          best_stock: rets[0]?.ticker ?? '—',
          worst_stock: rets[rets.length - 1]?.ticker ?? '—',
        },
      ]
    }),
  )
}

function ChartPage() {
  const [view, setView] = useState<'select' | 'sim'>('select')
  const [datasetId, setDatasetId] = useState<DatasetId>('synthetic')
  const [userPicks, setUserPicks] = useState<string[]>([])
  const [markowitz, setMarkowitz] = useState<OptimizeResponse | null>(null)
  const [qaoa, setQaoa] = useState<QAOAResponse | null>(null)
  const [qaoaError, setQaoaError] = useState<string | null>(null)
  const data = datasets[datasetId]

  useEffect(() => {
    if (view !== 'sim') return
    let cancelled = false
    setQaoa(null)
    setQaoaError(null)
    setMarkowitz(null)
    optimizeMarkowitz(datasetId).then((result) => {
      if (!cancelled) setMarkowitz(result)
    })
    optimizeQaoa(datasetId).then((result) => {
      if (!cancelled) setQaoa(result)
    }).catch((error: unknown) => {
      if (!cancelled) {
        setQaoaError(error instanceof Error ? error.message : 'QAOA request failed')
      }
    })
    return () => {
      cancelled = true
    }
  }, [view, datasetId])

  const portfolios = useMemo<Portfolio[]>(() => {
    return data.portfolios.map((p) => {
      if (p.id === 'user') {
        return {
          ...p,
          name: 'Your Picks',
          description: 'Your hand-picked basket',
          tickers: userPicks,
          n_assets: userPicks.length,
          values: equalWeightedValues(data, userPicks),
        }
      }
      if (p.id === 'classical' && markowitz) {
        return {
          ...p,
          description: 'Markowitz selection · five stocks · 20% each',
          tickers: markowitz.tickers,
          weights: markowitz.weights,
          sharpe: markowitz.sharpe,
          n_assets: markowitz.tickers.length,
          values: weightedValues(data, markowitz.tickers, markowitz.weights),
        }
      }
      if (p.id === 'qaoa') {
        if (!qaoa) {
          return {
            ...p,
            name: qaoaError ? 'QAOA unavailable' : 'QAOA (loading)',
            description: qaoaError ?? 'Loading the precomputed Qiskit result',
            tickers: [],
            n_assets: 0,
            values: Array.from({ length: data.timeline.length }, () => 100),
          }
        }
        return {
          ...p,
          description: `Qiskit QAOA · depth ${qaoa.depth} · 20% each`,
          tickers: qaoa.tickers,
          weights: qaoa.weights,
          sharpe: qaoa.sharpe,
          n_assets: qaoa.tickers.length,
          values: weightedValues(data, qaoa.tickers, qaoa.weights),
          approximation_ratio: qaoa.approximation_ratio,
          valid_fraction: qaoa.valid_fraction,
        }
      }
      return p
    })
  }, [data, userPicks, markowitz, qaoa, qaoaError])

  const summary = useMemo(() => summarize(data, portfolios), [data, portfolios])

  const maxStep = data.timeline.length - 1
  const { step, playing, speed, setSpeed, toggle, reset, seek } = usePlayback(maxStep)
  const isHistorical = datasetId !== 'synthetic'
  const periodLabel = isHistorical
    ? `${data.metadata.start_month ?? data.timeline[0]} – ${data.metadata.end_month ?? data.timeline[maxStep]}`
    : `${data.metadata.years} years`

  const handleDatasetChange = (nextDatasetId: DatasetId) => {
    if (nextDatasetId === datasetId) return
    const nextData = datasets[nextDatasetId]
    setDatasetId(nextDatasetId)
    setUserPicks((current) => {
      const retained = current.filter((ticker) => nextData.tickers.includes(ticker))
      if (retained.length > 0 || view === 'select') return retained
      return nextData.tickers.slice(0, 5)
    })
    setMarkowitz(null)
    setQaoa(null)
    setQaoaError(null)
    reset()
  }

  const yDomain = useMemo<[number, number]>(() => {
    const all = portfolios.flatMap((p) => p.values)
    const min = Math.min(...all, 100)
    const max = Math.max(...all, 100)
    return [Math.floor(min / 25) * 25, Math.ceil(max / 25) * 25]
  }, [portfolios])

  if (view === 'select') {
    return (
      <div className="app">
        <StockPicker
          stocks={data.stocks}
          correlationSummary={data.correlation_summary}
          correlationMatrix={data.correlation_matrix}
          tickers={data.tickers}
          selected={userPicks}
          datasetId={datasetId}
          onDatasetChange={handleDatasetChange}
          onChange={setUserPicks}
          onStart={() => {
            reset()
            setView('sim')
          }}
        />
        <footer className="footer muted">
          {isHistorical
            ? 'Historical adjusted-close proxy in local listing currencies; not investment advice.'
            : `Simulated data only — not investment advice. Price paths use ${data.metadata.model}.`}
        </footer>
      </div>
    )
  }

  const currentLabel = data.timeline[Math.min(Math.floor(step), maxStep)]
  const classicalLabel = markowitz
    ? datasetId === 'msci_top25'
      ? 'Markowitz (precomputed)'
      : 'Markowitz (live)'
    : 'Mean-Variance'
  const qaoaSimulator = datasetId === 'msci_top25'
    ? 'Qiskit Aer matrix-product-state simulator'
    : "Qiskit's statevector simulator"

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-kicker mono">Quantum Optimization · Stock Picking</div>
        <h1>Portfolio growth simulator</h1>
        <p className="hero-sub">
          Your {userPicks.length}-stock basket against {classicalLabel}, QAOA, and the
          total market over {isHistorical ? periodLabel : `${periodLabel} of correlated simulation`}.
          The QAOA basket is precomputed using the {qaoaSimulator}.
        </p>
        <div className="hero-stats">
          <div className="stat">
            <span className="stat-label muted">Your picks</span>
            <span className="stat-value mono">{userPicks.length} stocks</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">Period</span>
            <span className="stat-value mono">{periodLabel}</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">Model</span>
            <span className="stat-value mono">{data.metadata.model}</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">Markowitz</span>
            <span className="stat-value mono">
              {markowitz ? `Sharpe ${markowitz.sharpe.toFixed(2)}` : 'offline'}
            </span>
          </div>
          <div className="stat">
            <span className="stat-label muted">QAOA</span>
            <span className="stat-value mono">
              {qaoa
                ? `Mean ratio ${qaoa.approximation_ratio.toFixed(2)}`
                : qaoaError
                  ? 'offline'
                  : 'loading'}
            </span>
          </div>
        </div>
        <DatasetSelector value={datasetId} onChange={handleDatasetChange} />
        <div className="hero-actions">
          <button type="button" className="btn" onClick={() => setView('select')}>
            ← Change picks
          </button>
          <div className="pick-list mono">
            {userPicks.map((t) => (
              <span className="ticker" key={t}>
                {t}
              </span>
            ))}
          </div>
        </div>
      </header>

      <main>
        <section className="panel chart-panel">
          <PortfolioChart
            timeline={data.timeline}
            portfolios={portfolios}
            step={step}
            yDomain={yDomain}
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
            currentLabel={currentLabel}
          />
        </section>

        <section>
          <div className="section-head">
            <h2>Selection strategies</h2>
            <p className="muted">
              Markowitz and QAOA each select five stocks at 20% apiece. Values update with
              the playback cursor. Highlighted tickers show each basket's best and worst
              performers at the horizon; results are ordered by final value, highest first.
            </p>
          </div>
          <PortfolioCards portfolios={portfolios} summary={summary} step={step} />
        </section>
      </main>

      <footer className="footer muted">
        {isHistorical
          ? 'Historical proxy data — not investment advice. Optimizer estimates use the same period shown (in-sample); prices remain in local listing currencies.'
          : `Simulated data only — not investment advice. Price paths use ${data.metadata.model}.`}{' '}
        {data.metadata.weighting}
      </footer>
    </div>
  )
}

function App() {
  const pathname = window.location.pathname
  const page = pathname === '/chart' ? 'chart' : 'advisor'

  useEffect(() => {
    if (pathname !== '/chart' && pathname !== '/advisor') {
      window.history.replaceState(null, '', '/advisor')
    }
  }, [pathname])

  return (
    <>
      <header className="product-nav">
        <a className="product-brand mono" href="/advisor">Quantum Portfolio</a>
        <nav aria-label="Products">
          <a href="/advisor" aria-current={page === 'advisor' ? 'page' : undefined}>
            Advisor
          </a>
          <a href="/chart" aria-current={page === 'chart' ? 'page' : undefined}>
            Growth chart
          </a>
        </nav>
      </header>
      {page === 'chart' ? <ChartPage /> : <AdvisorPage />}
    </>
  )
}

export default App
