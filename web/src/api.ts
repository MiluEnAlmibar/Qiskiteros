import type { OptimizeResponse } from './types'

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
