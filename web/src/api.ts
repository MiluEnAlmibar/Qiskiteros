import type {
  AdvisorResponse,
  DatasetId,
  OptimizeResponse,
  QAOAResponse,
  UniverseResponse,
} from './types'

async function errorMessage(response: Response, action: string): Promise<string> {
  const body = await response.json().catch(() => null) as { detail?: string } | null
  return body?.detail ?? `${action} failed (${response.status})`
}

export async function getUniverse(datasetId: DatasetId): Promise<UniverseResponse> {
  const response = await fetch(`/api/universe?dataset_id=${encodeURIComponent(datasetId)}`)
  if (!response.ok) {
    throw new Error(await errorMessage(response, 'Loading stock universe'))
  }
  return (await response.json()) as UniverseResponse
}

export async function getAdvisorRecommendation(
  datasetId: DatasetId,
  holdings: string[],
  maxSwaps: 1 | 2 | 3,
  riskAversion: number,
): Promise<AdvisorResponse> {
  const response = await fetch('/api/advisor', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      dataset_id: datasetId,
      holdings,
      max_swaps: maxSwaps,
      risk_aversion: riskAversion,
    }),
  })
  if (!response.ok) {
    throw new Error(await errorMessage(response, 'Getting QAOA advice'))
  }
  return (await response.json()) as AdvisorResponse
}

export async function askChatbot(question: string): Promise<string | null> {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question }),
  })
  if (!response.ok) {
    throw new Error(await errorMessage(response, 'Chatbot request'))
  }
  const body = await response.json() as { answer: string | null }
  return body.answer
}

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
