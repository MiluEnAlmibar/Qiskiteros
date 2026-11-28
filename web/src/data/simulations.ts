import simulation from './simulation.json'
import msciTop10Simulation from './simulation_msci_top10.json'
import msciTop25Simulation from './simulation_msci_top25.json'
import type { DatasetId, Simulation } from '../types'

export const simulationDatasets: Record<DatasetId, Simulation> = {
  synthetic: simulation as unknown as Simulation,
  msci_top10: msciTop10Simulation as unknown as Simulation,
  msci_top25: msciTop25Simulation as unknown as Simulation,
}
