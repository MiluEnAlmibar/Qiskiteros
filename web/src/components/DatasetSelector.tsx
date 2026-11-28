import type { DatasetId } from '../types'

interface Props {
  value: DatasetId
  onChange: (datasetId: DatasetId) => void
}

const datasets: { id: DatasetId; label: string }[] = [
  { id: 'synthetic', label: 'Synthetic' },
  { id: 'msci_top10', label: 'MSCI proxy · Top 10' },
  { id: 'msci_top25', label: 'MSCI proxy · Top 25' },
]

export function DatasetSelector({ value, onChange }: Props) {
  return (
    <div className="dataset-selector" role="group" aria-label="Select dataset">
      <span className="dataset-selector-label muted">Dataset</span>
      {datasets.map((dataset) => (
        <button
          key={dataset.id}
          type="button"
          className="btn"
          aria-pressed={value === dataset.id}
          onClick={() => onChange(dataset.id)}
        >
          {dataset.label}
        </button>
      ))}
    </div>
  )
}
