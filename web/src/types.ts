export type DatasetId = 'synthetic' | 'msci_top10' | 'msci_top25'

export interface StockMeta {
  ticker: string
  company: string
  sector: string
  expected_return: number
  risk: number
}

export interface CorrelationSummary {
  avg: number
  min_ticker: string
  min_corr: number
  max_ticker: string
  max_corr: number
}

export interface Portfolio {
  id: string
  name: string
  description: string
  color: string
  tickers: string[]
  n_assets: number
  values: number[]
  weights?: Record<string, number>
  sharpe?: number
  approximation_ratio?: number
  valid_fraction?: number
}

export interface SimulationSummary {
  final_value: number
  total_return_pct: number
  best_stock: string
  worst_stock: string
}

export interface Simulation {
  metadata: {
    title: string
    years: number
    steps_per_year: number
    n_steps: number
    seed: number
    model: string
    base_value: number
    weighting: string
    selection_note: string
    start_month?: string
    end_month?: string
  }
  timeline: string[]
  tickers: string[]
  stock_prices: Record<string, number[]>
  stock_series: Record<string, number[]>
  stocks: StockMeta[]
  correlation_matrix: number[][]
  correlation_summary: Record<string, CorrelationSummary>
  portfolios: Portfolio[]
  summary: Record<string, SimulationSummary>
}

export interface Point {
  label: string
  [portfolioId: string]: string | number | null
}

export interface OptimizeResponse {
  algorithm: string
  tickers: string[]
  weights: Record<string, number>
  expected_return: number
  risk: number
  sharpe: number
  utility: number
  n_select: number
  selection: string
  weighting: string
  risk_aversion: number
}

export interface UniverseResponse {
  tickers: string[]
  expected_returns: number[]
  risks: number[]
  covariance_matrix: number[][]
  stocks: StockMeta[]
}

export interface PortfolioMetrics {
  expected_return: number
  risk: number
  sharpe: number
  utility: number
}

export interface AdvisorSwap {
  sell_ticker: string
  buy_ticker: string
  utility_before: number
  utility_after: number
  local_optimum_ratio: number | null
  depth: number | null
  shots: number | null
  valid_fraction: number | null
}

export interface AdvisorPlan {
  algorithm: string
  current_tickers: string[]
  recommended_tickers: string[]
  swaps: AdvisorSwap[]
  before: PortfolioMetrics
  after: PortfolioMetrics
  n_holdings: number
  weighting: 'equal'
  max_swaps: 1 | 2 | 3
}

export interface AdvisorResponse {
  qaoa: AdvisorPlan
  classical: AdvisorPlan
  cache_hit: boolean
}

export interface QAOAResponse extends OptimizeResponse {
  depth: number
  shots: number
  valid_fraction: number
  approximation_ratio: number
  probability_optimal: number
}
