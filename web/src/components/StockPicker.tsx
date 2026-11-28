import { useMemo } from 'react'
import type { CorrelationSummary, DatasetId, StockMeta } from '../types'
import { DatasetSelector } from './DatasetSelector'
import { StockCard } from './StockCard'

interface Props {
  stocks: StockMeta[]
  correlationSummary: Record<string, CorrelationSummary>
  correlationMatrix: number[][]
  tickers: string[]
  selected: string[]
  datasetId: DatasetId
  onDatasetChange: (datasetId: DatasetId) => void
  onChange: (next: string[]) => void
  onStart: () => void
}

export function StockPicker({
  stocks,
  correlationSummary,
  correlationMatrix,
  tickers,
  selected,
  datasetId,
  onDatasetChange,
  onChange,
  onStart,
}: Props) {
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
        <div className="hero-kicker mono">Quantum Optimization · Stock Picking</div>
        <h1>Build your portfolio</h1>
        <p className="hero-sub">
          Pick any number of stocks from the selected dataset. Then compare your basket
          against QAOA, a classical optimizer, and the equal-weighted market over the
          selected period.
        </p>
      </header>

      <DatasetSelector value={datasetId} onChange={onDatasetChange} />

      <div className="picker-toolbar">
        <div>
          <strong>{selected.length}</strong>
          <span className="muted"> of {stocks.length} stocks selected</span>
        </div>
        <div className="picker-actions">
          <button
            type="button"
            className="btn"
            onClick={() => onChange(stocks.map((s) => s.ticker))}
            disabled={selected.length === stocks.length}
          >
            Select all
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => onChange([])}
            disabled={selected.length === 0}
          >
            Clear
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
            ? 'Select at least one stock to enter the simulation.'
            : selected.length === 1
              ? 'A one-stock basket is bold — and undiversified.'
              : `${selected.length}-stock basket ready.`}
        </div>
        <button
          type="button"
          className="btn btn-primary btn-lg"
          onClick={onStart}
          disabled={selected.length === 0}
        >
          Run simulation →
        </button>
      </div>
    </div>
  )
}
