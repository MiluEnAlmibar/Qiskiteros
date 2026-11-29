import { useEffect, useMemo, useState } from 'react'
import { simulationDatasets as datasets } from './data/simulations'
import type {
  OptimizeResponse,
  Portfolio,
  QAOAResponse,
  Simulation,
} from './types'
import { optimizeMarkowitz, optimizeQaoa } from './api'
import { usePlayback } from './usePlayback'
import { StockPicker } from './components/StockPicker'
import { PortfolioChart } from './components/PortfolioChart'
import { Controls } from './components/Controls'
import { PortfolioCards } from './components/PortfolioCards'
import { AdvisorPage } from './components/AdvisorPage'
import { ChatbotProvider } from './components/Chatbot'
import { LocaleProvider, useLocale } from './locale'
import './App.css'

const DATASET_ID = 'msci_top25'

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
  const { t } = useLocale()
  const [view, setView] = useState<'select' | 'sim'>('select')
  const [userPicks, setUserPicks] = useState<string[]>([])
  const [markowitz, setMarkowitz] = useState<OptimizeResponse | null>(null)
  const [qaoa, setQaoa] = useState<QAOAResponse | null>(null)
  const [qaoaError, setQaoaError] = useState<string | null>(null)
  const data = datasets[DATASET_ID]

  useEffect(() => {
    if (view !== 'sim') return
    let cancelled = false
    setQaoa(null)
    setQaoaError(null)
    setMarkowitz(null)
    optimizeMarkowitz(DATASET_ID).then((result) => {
      if (!cancelled) setMarkowitz(result)
    })
    optimizeQaoa(DATASET_ID).then((result) => {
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
          name: t('Your Picks'),
          description: t('Your hand-picked basket'),
          tickers: userPicks,
          n_assets: userPicks.length,
          values: equalWeightedValues(data, userPicks),
        }
      }
      if (p.id === 'classical' && markowitz) {
        return {
          ...p,
          description: t('Markowitz selection · five stocks · 20% each'),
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
            name: qaoaError ? t('QAOA unavailable') : t('QAOA (loading)'),
            description: qaoaError ? t(qaoaError) : t('Loading the precomputed Qiskit result'),
            tickers: [],
            n_assets: 0,
            values: Array.from({ length: data.timeline.length }, () => 100),
          }
        }
        return {
          ...p,
          description: t('Qiskit QAOA · depth {depth} · 20% each', { depth: qaoa.depth }),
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
  }, [data, userPicks, markowitz, qaoa, qaoaError, t])

  const summary = useMemo(() => summarize(data, portfolios), [data, portfolios])

  const maxStep = data.timeline.length - 1
  const { step, playing, speed, setSpeed, toggle, reset, seek } = usePlayback(maxStep)
  const periodLabel =
    `${data.metadata.start_month ?? data.timeline[0]} – ${data.metadata.end_month ?? data.timeline[maxStep]}`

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
          {t('Historical adjusted-close proxy in local listing currencies; not investment advice.')}
        </footer>
      </div>
    )
  }

  const currentLabel = data.timeline[Math.min(Math.floor(step), maxStep)]
  const classicalLabel = markowitz ? t('Markowitz (precomputed)') : t('Mean-Variance')
  const qaoaSimulator = t('Qiskit Aer matrix-product-state simulator')

  return (
    <div className="app">
      <header className="hero">
        <div className="hero-kicker mono">{t('Quantum Optimization · Stock Picking')}</div>
        <h1>{t('Portfolio growth simulator')}</h1>
        <p className="hero-sub">
          {t(
            'Your {count}-stock basket against {classical}, QAOA, and the total market over {period}. The QAOA basket is precomputed using the {simulator}.',
            {
              count: userPicks.length,
              classical: classicalLabel,
              period: periodLabel,
              simulator: qaoaSimulator,
            },
          )}
        </p>
        <div className="hero-stats">
          <div className="stat">
            <span className="stat-label muted">{t('Your picks')}</span>
            <span className="stat-value mono">{t('{count} stocks', { count: userPicks.length })}</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">{t('Period')}</span>
            <span className="stat-value mono">{periodLabel}</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">{t('Model')}</span>
            <span className="stat-value mono">{data.metadata.model}</span>
          </div>
          <div className="stat">
            <span className="stat-label muted">{t('Markowitz')}</span>
            <span className="stat-value mono">
              {markowitz ? `${t('Sharpe')} ${markowitz.sharpe.toFixed(2)}` : t('offline')}
            </span>
          </div>
          <div className="stat">
            <span className="stat-label muted">{t('QAOA')}</span>
            <span className="stat-value mono">
              {qaoa
                ? t('Mean ratio {value}', { value: qaoa.approximation_ratio.toFixed(2) })
                : qaoaError
                  ? t('offline')
                  : t('loading')}
            </span>
          </div>
        </div>
        <div className="hero-actions">
          <button type="button" className="btn" onClick={() => setView('select')}>
            {t('← Change picks')}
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
            <h2>{t('Selection strategies')}</h2>
            <p className="muted">
              {t("Markowitz and QAOA each select five stocks at 20% apiece. Values update with the playback cursor. Highlighted tickers show each basket's best and worst performers at the horizon; results are ordered by final value, highest first.")}
            </p>
          </div>
          <PortfolioCards portfolios={portfolios} summary={summary} step={step} />
        </section>
      </main>

      <footer className="footer muted">
        {t('Historical proxy data — not investment advice. Optimizer estimates use the same period shown (in-sample); prices remain in local listing currencies.')} {data.metadata.weighting}
      </footer>
    </div>
  )
}

function AppContent() {
  const { language, setLanguage, t } = useLocale()
  const pathname = window.location.pathname
  const page = pathname === '/chart' ? 'chart' : 'advisor'

  useEffect(() => {
    if (pathname !== '/chart' && pathname !== '/advisor') {
      window.history.replaceState(null, '', '/advisor')
    }
  }, [pathname])

  return (
    <ChatbotProvider>
      <header className="product-nav">
        <a className="product-brand mono" href="/advisor">Quantum Portfolio</a>
        <div className="language-toggle" role="group" aria-label={t('Language')}>
          <button
            type="button"
            aria-label={t('English language')}
            aria-pressed={language === 'en'}
            onClick={() => setLanguage('en')}
          >
            EN
          </button>
          <span aria-hidden="true">|</span>
          <button
            type="button"
            aria-label={t('Spanish language')}
            aria-pressed={language === 'es'}
            onClick={() => setLanguage('es')}
          >
            ES
          </button>
          <span aria-hidden="true">|</span>
          <button
            type="button"
            aria-label={t('French language')}
            aria-pressed={language === 'fr'}
            onClick={() => setLanguage('fr')}
          >
            FR
          </button>
        </div>
      </header>
      {page === 'chart' ? <ChartPage /> : <AdvisorPage />}
      <footer className="footer muted global-disclaimer">
        {t('This tool is for educational purposes only and does not constitute investment advice.')} {' '}
        {t('Past performance does not guarantee future results.')}
      </footer>
    </ChatbotProvider>
  )
}

function App() {
  return (
    <LocaleProvider>
      <AppContent />
    </LocaleProvider>
  )
}

export default App
