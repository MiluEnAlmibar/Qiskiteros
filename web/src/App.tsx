import { useMemo } from 'react'
import simulation from './data/simulation.json'
import type { Simulation } from './types'
import { usePlayback } from './usePlayback'
import { PortfolioChart } from './components/PortfolioChart'
import { Controls } from './components/Controls'
import { PortfolioCards } from './components/PortfolioCards'
import './App.css'

const data = simulation as unknown as Simulation

function App() {
  const maxStep = data.timeline.length - 1
  const { step, playing, speed, setSpeed, toggle, reset, seek } = usePlayback(maxStep)

  const yDomain = useMemo<[number, number]>(() => {
    const all = data.portfolios.flatMap((p) => p.values)
    const min = Math.min(...all, 100)
    const max = Math.max(...all, 100)
    return [Math.floor(min / 25) * 25, Math.ceil(max / 25) * 25]
  }, [])

  const currentLabel = data.timeline[Math.min(Math.floor(step), maxStep)]

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-kicker mono">Quantum Optimization · Stock Picking</div>
        <h1>Portfolio growth simulator</h1>
        <p className="hero-sub">
          Four selection strategies on a 10-stock fictional universe, driven by a correlated
          multi-year simulation. QAOA, Mean-Variance, and User Selection currently pick five
          stocks at random — placeholders until real optimizers are wired in.
        </p>
        <div className="hero-stats">
          <div className="stat">
            <span className="stat-label muted">Universe</span>
            <span className="stat-value mono">{data.tickers.length} stocks</span>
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
            <span className="stat-label muted">Seed</span>
            <span className="stat-value mono">#{data.metadata.seed}</span>
          </div>
        </div>
      </header>

      <main>
        <section className="panel chart-panel">
          <PortfolioChart
            timeline={data.timeline}
            portfolios={data.portfolios}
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
              Values update live with the playback cursor. Highlighted tickers are the best and
              worst performers inside each basket at the horizon.
            </p>
          </div>
          <PortfolioCards
            portfolios={data.portfolios}
            summary={data.summary}
            step={step}
          />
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
