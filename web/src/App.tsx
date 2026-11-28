import { useEffect, useMemo, useState } from 'react'
import simulation from './data/simulation.json'
import type { OptimizeResponse, Portfolio, QAOAResponse, Simulation } from './types'
import { optimizeMarkowitz, optimizeQaoa } from './api'
import { usePlayback } from './usePlayback'
import { StockPicker } from './components/StockPicker'
import { PortfolioChart } from './components/PortfolioChart'
import { Controls } from './components/Controls'
import { PortfolioCards } from './components/PortfolioCards'
import './App.css'

const data = simulation as unknown as Simulation

function weightedValues(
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

function equalWeightedValues(picks: string[]): number[] {
  const n = data.timeline.length
  if (picks.length === 0) return Array.from({ length: n }, () => 100)
  return Array.from({ length: n }, (_, t) => {
    const sum = picks.reduce((acc, ticker) => acc + data.stock_series[ticker][t], 0)
    return sum / picks.length
  })
}

function summarize(portfolios: Portfolio[]) {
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

function App() {
  const [view, setView] = useState<'select' | 'sim'>('select')
  const [userPicks, setUserPicks] = useState<string[]>([])
  const [markowitz, setMarkowitz] = useState<OptimizeResponse | null>(null)
  const [qaoa, setQaoa] = useState<QAOAResponse | null>(null)
  const [qaoaError, setQaoaError] = useState<string | null>(null)

  useEffect(() => {
    if (view !== 'sim') return
    let cancelled = false
    setQaoa(null)
    setQaoaError(null)
    optimizeMarkowitz(5).then((result) => {
      if (!cancelled) setMarkowitz(result)
    })
    optimizeQaoa().then((result) => {
      if (!cancelled) setQaoa(result)
    }).catch((error: unknown) => {
      if (!cancelled) {
        setQaoaError(error instanceof Error ? error.message : 'QAOA request failed')
      }
    })
    return () => {
      cancelled = true
    }
  }, [view])

  const portfolios = useMemo<Portfolio[]>(() => {
    return data.portfolios.map((p) => {
      if (p.id === 'user') {
        return {
          ...p,
          name: 'Your Picks',
          description: 'Your hand-picked basket',
          tickers: userPicks,
          n_assets: userPicks.length,
          values: equalWeightedValues(userPicks),
        }
      }
      if (p.id === 'classical' && markowitz) {
        return {
          ...p,
          description: 'Classical Markowitz mean-variance optimizer',
          tickers: markowitz.tickers,
          weights: markowitz.weights,
          sharpe: markowitz.sharpe,
          n_assets: markowitz.tickers.length,
          values: weightedValues(markowitz.tickers, markowitz.weights),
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
          description: `Qiskit QAOA · depth ${qaoa.depth}`,
          tickers: qaoa.tickers,
          weights: qaoa.weights,
          sharpe: qaoa.sharpe,
          n_assets: qaoa.tickers.length,
          values: weightedValues(qaoa.tickers, qaoa.weights),
          approximation_ratio: qaoa.approximation_ratio,
          valid_fraction: qaoa.valid_fraction,
        }
      }
      return p
    })
  }, [userPicks, markowitz, qaoa, qaoaError])

  const summary = useMemo(() => summarize(portfolios), [portfolios])

  const maxStep = data.timeline.length - 1
  const { step, playing, speed, setSpeed, toggle, reset, seek } = usePlayback(maxStep)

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
          onChange={setUserPicks}
          onStart={() => {
            reset()
            setView('sim')
          }}
        />
        <footer className="footer muted">
          Simulated data only — not investment advice. Price paths use{' '}
          {data.metadata.model}.
        </footer>
      </div>
    )
  }

  const currentLabel = data.timeline[Math.min(Math.floor(step), maxStep)]
  const classicalLabel = markowitz ? 'Markowitz (live)' : 'Mean-Variance'

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-kicker mono">Quantum Optimization · Stock Picking</div>
        <h1>Portfolio growth simulator</h1>
        <p className="hero-sub">
          Your {userPicks.length}-stock basket against {classicalLabel}, QAOA, and the
          total market over five correlated simulated years. The QAOA basket is
          precomputed using Qiskit's statevector simulator.
        </p>
        <div className="hero-stats">
          <div className="stat">
            <span className="stat-label muted">Your picks</span>
            <span className="stat-value mono">{userPicks.length} stocks</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">Horizon</span>
            <span className="stat-value mono">{data.metadata.years} years</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">Model</span>
            <span className="stat-value mono">Correlated GBM</span>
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
              Values update live with the playback cursor. Highlighted tickers are the best
              and worst performers inside each basket at the horizon.
            </p>
          </div>
          <PortfolioCards portfolios={portfolios} summary={summary} step={step} />
        </section>
      </main>

      <footer className="footer muted">
        Simulated data only — not investment advice. Price paths use{' '}
        {data.metadata.model}; {data.metadata.weighting}.
      </footer>
    </div>
  )
}

export default App
