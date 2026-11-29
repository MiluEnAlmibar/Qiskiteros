import type { Portfolio, SimulationSummary } from '../types'
import { useLocale } from '../locale'

interface Props {
  portfolios: Portfolio[]
  summary: Record<string, SimulationSummary>
  step: number
}

export function PortfolioCards({ portfolios, summary, step }: Props) {
  const { t } = useLocale()
  const rankedPortfolios = [...portfolios].sort(
    (a, b) =>
      (b.values[b.values.length - 1] ?? 100) -
      (a.values[a.values.length - 1] ?? 100),
  )

  return (
    <div className="cards">
      {rankedPortfolios.map((p, rank) => {
        const last = p.values.length - 1
        const idx = Number.isFinite(step)
          ? Math.max(0, Math.min(Math.floor(step), last))
          : 0
        const value = p.values[idx] ?? 100
        const ret = value - 100
        const up = ret >= 0
        const info = summary[p.id]

        return (
          <article className="card" key={p.id} style={{ ['--accent' as string]: p.color }}>
            <header className="card-head">
              <div className="card-title">
                <span className="swatch lg" style={{ background: p.color }} />
                <div>
                  <h3>{t(p.name)}</h3>
                  <p className="muted">{t(p.description)}</p>
                </div>
              </div>
              <span className="badge mono">
                {t('#{rank} · {count} assets', { rank: rank + 1, count: p.n_assets })}
                {p.sharpe !== undefined ? ` · s ${p.sharpe.toFixed(2)}` : ''}
              </span>
            </header>

            <div className="card-metrics">
              <div>
                <div className="metric-label muted">{t('Value')}</div>
                <div className="metric-value mono">{value.toFixed(1)}</div>
              </div>
              <div>
                <div className="metric-label muted">{t('Return')}</div>
                <div className={`metric-value mono ${up ? 'up' : 'down'}`}>
                  {up ? '+' : ''}
                  {ret.toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="chips">
              {p.tickers.map((ticker) => {
                const weight = p.weights?.[ticker]
                return (
                  <span
                    className={`ticker ${
                      ticker === info.best_stock ? 'best' : ticker === info.worst_stock ? 'worst' : ''
                    }`}
                    key={ticker}
                    title={
                      ticker === info.best_stock
                        ? t('Best performer in this basket')
                        : ticker === info.worst_stock
                          ? t('Weakest performer in this basket')
                          : ticker
                    }
                  >
                    {ticker}
                    {weight !== undefined ? ` ${Math.round(weight * 100)}%` : ''}
                  </span>
                )
              })}
            </div>

            <footer className="card-foot muted">
              {p.approximation_ratio !== undefined && p.valid_fraction !== undefined ? (
                <>
                  {t('Mean feasible ratio {ratio} · {percent}% feasible shots', {
                    ratio: p.approximation_ratio.toFixed(2),
                    percent: (p.valid_fraction * 100).toFixed(1),
                  })}
                </>
              ) : (
                t('{best} leads · {worst} lags at horizon', {
                  best: info.best_stock,
                  worst: info.worst_stock,
                })
              )}
            </footer>
          </article>
        )
      })}
    </div>
  )
}
