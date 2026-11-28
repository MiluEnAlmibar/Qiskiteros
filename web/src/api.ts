import type { DatasetId, OptimizeResponse, QAOAResponse } from './types'

export async function optimizeMarkowitz(
  datasetId: DatasetId = 'synthetic',
): Promise<OptimizeResponse | null> {
  try {
    const res = await fetch('/api/optimize/markowitz', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        dataset_id: datasetId,
        n_select: 5,
        selection: 'exact',
        weighting: 'equal',
      }),
    })
    if (!res.ok) return null
    return (await res.json()) as OptimizeResponse
  } catch {
    return null
  }
}

export async function optimizeQaoa(
  datasetId: DatasetId = 'synthetic',
): Promise<QAOAResponse> {
  const res = await fetch('/api/optimize/qaoa', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      dataset_id: datasetId,
      n_select: 5,
      risk_aversion: 1,
      selection: 'exact',
      weighting: 'equal',
    }),
  })
  if (!res.ok) {
    const body = await res.json().catch(() => null) as { detail?: string } | null
    throw new Error(body?.detail ?? `QAOA request failed (${res.status})`)
  }
  return (await res.json()) as QAOAResponse
}
