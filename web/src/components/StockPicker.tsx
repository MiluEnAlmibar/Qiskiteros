import { useMemo } from 'react'
import type { CorrelationSummary, StockMeta } from '../types'
import { StockCard } from './StockCard'
import { useLocale } from '../locale'

interface Props {
  stocks: StockMeta[]
  correlationSummary: Record<string, CorrelationSummary>
  correlationMatrix: number[][]
  tickers: string[]
  selected: string[]
  onChange: (next: string[]) => void
  onStart: () => void
}

export function StockPicker({
  stocks,
  correlationSummary,
  correlationMatrix,
  tickers,
  selected,
  onChange,
  onStart,
}: Props) {
  const { t } = useLocale()
  const selectedSet = useMemo(() => new Set(selected), [selected])

  const basketCorr = (ticker: string): number | null => {
    const others = selected.filter((t) => t !== ticker)
    if (others.length === 0) return null
    const i = tickers.indexOf(ticker)
    const sum = others.reduce((acc, t) => {
      const j = tickers.indexOf(t)
      return acc + correlationMatrix[i][j]
    }, 0)
    return sum / others.length
  }

  const toggle = (ticker: string) => {
    if (selectedSet.has(ticker)) onChange(selected.filter((t) => t !== ticker))
    else onChange([...selected, ticker])
  }

  return (
    <div className="picker">
      <header className="hero">
        <div className="hero-kicker mono">{t('Quantum Optimization · Stock Picking')}</div>
        <h1>{t('Build your portfolio')}</h1>
        <p className="hero-sub">
          {t('Pick any number of stocks from the MSCI World top-25 proxy. Then compare your basket against QAOA, a classical optimizer, and the equal-weighted market over the historical period.')}
        </p>
      </header>

      <div className="picker-toolbar">
        <div>
          <strong>{selected.length}</strong>
          <span className="muted"> {t('of {count} stocks selected', { count: stocks.length })}</span>
        </div>
        <div className="picker-actions">
          <button
            type="button"
            className="btn"
            onClick={() => onChange(stocks.map((s) => s.ticker))}
            disabled={selected.length === stocks.length}
          >
            {t('Select all')}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => onChange([])}
            disabled={selected.length === 0}
          >
            {t('Clear')}
          </button>
        </div>
      </div>

      <div className="stock-grid">
        {stocks.map((s) => (
          <StockCard
            key={s.ticker}
            stock={s}
            corr={correlationSummary[s.ticker]}
            selected={selectedSet.has(s.ticker)}
            basketCorr={basketCorr(s.ticker)}
            onToggle={() => toggle(s.ticker)}
          />
        ))}
      </div>

      <div className="picker-cta">
        <div className="muted">
          {selected.length === 0
            ? t('Select at least one stock to enter the simulation.')
            : selected.length === 1
              ? t('A one-stock basket is bold — and undiversified.')
              : t('{count}-stock basket ready.', { count: selected.length })}
        </div>
        <button
          type="button"
          className="btn btn-primary btn-lg"
          onClick={onStart}
          disabled={selected.length === 0}
        >
          {t('Run simulation →')}
        </button>
      </div>
    </div>
  )
}
