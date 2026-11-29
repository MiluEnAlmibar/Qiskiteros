import type { Portfolio, SimulationSummary } from '../types'

interface Props {
  portfolios: Portfolio[]
  summary: Record<string, SimulationSummary>
  step: number
}

export function PortfolioCards({ portfolios, summary, step }: Props) {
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
                  <h3>{p.name}</h3>
                  <p className="muted">{p.description}</p>
                </div>
              </div>
              <span className="badge mono">
                #{rank + 1} · {p.n_assets} assets
                {p.sharpe !== undefined ? ` · s ${p.sharpe.toFixed(2)}` : ''}
              </span>
            </header>

            <div className="card-metrics">
              <div>
                <div className="metric-label muted">Value</div>
                <div className="metric-value mono">{value.toFixed(1)}</div>
              </div>
              <div>
                <div className="metric-label muted">Return</div>
                <div className={`metric-value mono ${up ? 'up' : 'down'}`}>
                  {up ? '+' : ''}
                  {ret.toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="chips">
              {p.tickers.map((t) => {
                const weight = p.weights?.[t]
                return (
                  <span
                    className={`ticker ${
                      t === info.best_stock ? 'best' : t === info.worst_stock ? 'worst' : ''
                    }`}
                    key={t}
                    title={
                      t === info.best_stock
                        ? 'Best performer in this basket'
                        : t === info.worst_stock
                          ? 'Weakest performer in this basket'
                          : t
                    }
                  >
                    {t}
                    {weight !== undefined ? ` ${Math.round(weight * 100)}%` : ''}
                  </span>
                )
              })}
            </div>

            <footer className="card-foot muted">
              {p.approximation_ratio !== undefined && p.valid_fraction !== undefined ? (
                <>
                  Mean feasible ratio {p.approximation_ratio.toFixed(2)} ·{' '}
                  {(p.valid_fraction * 100).toFixed(1)}% feasible shots
                </>
              ) : (
                `${info.best_stock} leads · ${info.worst_stock} lags at horizon`
              )}
            </footer>
          </article>
        )
      })}
    </div>
  )
}
