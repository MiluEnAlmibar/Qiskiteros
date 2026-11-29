import { useState } from 'react'
import type { CorrelationSummary, StockMeta } from '../types'
import { useLocale } from '../locale'

interface Props {
  stock: StockMeta
  corr: CorrelationSummary
  selected: boolean
  basketCorr: number | null
  onToggle: () => void
}

const RISK_MAX = 0.36
const RETURN_MAX = 0.36
const LOGO_DOMAINS: Record<string, string> = {
  AAPL: 'apple.com',
  XOM: 'exxonmobil.com',
  MSFT: 'microsoft.com',
  WMT: 'walmart.com',
  AMZN: 'amazon.com',
  'BRK-B': 'berkshirehathaway.com',
  CVX: 'chevron.com',
  JNJ: 'jnj.com',
  'NESN.SW': 'nestle.com',
  PG: 'pg.com',
  KO: 'coca-colacompany.com',
  IBM: 'ibm.com',
  GOOGL: 'google.com',
  SHEL: 'shell.com',
  VZ: 'verizon.com',
  '0005.HK': 'hsbc.com',
  GE: 'ge.com',
  JPM: 'jpmorganchase.com',
  ORCL: 'oracle.com',
  PFE: 'pfizer.com',
  DIS: 'thewaltdisneycompany.com',
  SAP: 'sap.com',
  INTC: 'intel.com',
  SLB: 'slb.com',
  WFC: 'wellsfargo.com',
}

export function StockCard({ stock, corr, selected, basketCorr, onToggle }: Props) {
  const { t } = useLocale()
  const [logoUnavailable, setLogoUnavailable] = useState(false)
  const riskPct = Math.round(stock.risk * 1000) / 10
  const retPct = Math.round(stock.expected_return * 1000) / 10
  const riskWidth = Math.min(100, (stock.risk / RISK_MAX) * 100)
  const returnWidth = Math.min(100, (Math.abs(stock.expected_return) / RETURN_MAX) * 100)
  const logoDomain = LOGO_DOMAINS[stock.ticker]
  const logoUrl = logoDomain
    ? `https://www.google.com/s2/favicons?domain=${logoDomain}&sz=128`
    : undefined

  return (
    <button
      type="button"
      className={`stock-card ${selected ? 'selected' : ''}`}
      onClick={onToggle}
      aria-pressed={selected}
    >
      <div className="stock-card-top">
        <div className="stock-identity">
          <div className="stock-logo" aria-hidden="true">
            {logoUrl && !logoUnavailable ? (
              <img
                src={logoUrl}
                alt=""
                loading="lazy"
                onError={() => setLogoUnavailable(true)}
              />
            ) : (
              <span>{stock.ticker.slice(0, 2)}</span>
            )}
          </div>
          <div>
            <div className="stock-ticker mono">{stock.ticker}</div>
            <div className="stock-name"><span>{stock.company}</span></div>
          </div>
        </div>
        <span className={`select-mark ${selected ? 'on' : ''}`} aria-hidden>
          {selected ? '✓' : '+'}
        </span>
      </div>

      <div className="stock-sector">{t(stock.sector)}</div>

      <div className="stock-metrics">
        <div className="stock-metric">
          <div className="metric-label muted">{t('Risk')}</div>
          <div className="risk-row">
            <div className="risk-bar" aria-hidden>
              <div className="risk-fill" style={{ width: `${riskWidth}%` }} />
            </div>
            <span className="mono risk-val">{riskPct.toFixed(1)}%</span>
          </div>
        </div>
        <div className="stock-metric">
          <div className="metric-label muted">{t('Exp. return')}</div>
          <div className="return-row">
            <div className="return-bar" aria-hidden>
              <div
                className={`return-fill${stock.expected_return < 0 ? ' negative' : ''}`}
                style={{ width: `${returnWidth}%` }}
              />
            </div>
            <span className={`mono ret-val${stock.expected_return < 0 ? ' negative' : ''}`}>
              {retPct > 0 ? '+' : ''}{retPct.toFixed(1)}%
            </span>
          </div>
        </div>
      </div>

      <div className="stock-corr">
        <div className="metric-label muted">{t('Correlations')}</div>
        <div className="corr-row mono">
          <span>avg {corr.avg.toFixed(2)}</span>
          <span className="corr-sep">·</span>
          <span className="corr-high" title={t('Most correlated: {ticker}', { ticker: corr.max_ticker })}>
            ↑ {corr.max_ticker} {corr.max_corr.toFixed(2)}
          </span>
          <span className="corr-sep">·</span>
          <span className="corr-low" title={t('Least correlated: {ticker}', { ticker: corr.min_ticker })}>
            ↓ {corr.min_ticker} {corr.min_corr.toFixed(2)}
          </span>
        </div>
      </div>

      {basketCorr !== null && (
        <div className={`basket-corr mono ${basketCorr > 0.65 ? 'warn' : basketCorr < 0.35 ? 'good' : ''}`}>
          {t('corr with your basket: {value}', { value: basketCorr.toFixed(2) })}
        </div>
      )}
    </button>
  )
}
