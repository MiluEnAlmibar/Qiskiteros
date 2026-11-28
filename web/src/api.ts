import type { OptimizeResponse, QAOAResponse } from './types'

export async function optimizeMarkowitz(
  nSelect = 5,
): Promise<OptimizeResponse | null> {
  try {
    const res = await fetch('/api/optimize/markowitz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        n_select: nSelect,
        selection: 'exact',
        weighting: 'markowitz',
      }),
    })
    if (!res.ok) return null
    return (await res.json()) as OptimizeResponse
  } catch {
    return null
  }
}

export async function optimizeQaoa(): Promise<QAOAResponse> {
  const res = await fetch('/api/optimize/qaoa', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      n_select: 5,
      risk_aversion: 1,
      selection: 'exact',
      weighting: 'markowitz',
    }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null) as { detail?: string } | null
    throw new Error(body?.detail ?? `QAOA request failed (${res.status})`)
  }
  return (await res.json()) as QAOAResponse
}
