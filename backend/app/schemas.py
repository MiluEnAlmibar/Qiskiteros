"""Pydantic request/response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DatasetId = Literal["synthetic", "msci_top10", "msci_top25"]


class MarkowitzRequest(BaseModel):
    dataset_id: DatasetId = Field(
        "synthetic", description="Dataset used for portfolio optimization"
    )
    n_select: Literal[5] = Field(5, description="Exactly five stocks are selected")
    risk_aversion: float = Field(
        1.0, gt=0, description="λ in the mean-variance objective"
    )
    weighting: Literal["equal"] = Field(
        "equal", description="Selected stocks receive equal allocations"
    )
    selection: Literal["exact"] = Field(
        "exact", description="Search all five-stock subsets"
    )


class QAOARequest(BaseModel):
    dataset_id: DatasetId = Field(
        "synthetic", description="Dataset used for portfolio optimization"
    )
    n_select: Literal[5] = Field(5, description="Exactly five stocks are selected")
    risk_aversion: float = Field(
        1.0, gt=0, description="Risk aversion in the mean-variance objective"
    )
    weighting: Literal["equal"] = Field(
        "equal", description="Selected stocks receive equal allocations"
    )
    selection: Literal["exact"] = Field(
        "exact", description="QAOA selects exactly five stocks"
    )


class StockInfo(BaseModel):
    ticker: str
    company: str
    sector: str
    expected_return: float
    risk: float


class UniverseResponse(BaseModel):
    tickers: list[str]
    expected_returns: list[float]
    risks: list[float]
    covariance_matrix: list[list[float]]
    stocks: list[StockInfo]


class OptimizeResponse(BaseModel):
    algorithm: str
    tickers: list[str]
    weights: dict[str, float]
    expected_return: float
    risk: float
    sharpe: float
    utility: float
    n_select: int
    selection: str
    weighting: str
    risk_aversion: float


class QAOAOptimizeResponse(OptimizeResponse):
    depth: int
    shots: int
    valid_fraction: float
    approximation_ratio: float
    probability_optimal: float


class HealthResponse(BaseModel):
    status: str
    version: str
