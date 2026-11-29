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


class AdvisorRequest(BaseModel):
    dataset_id: DatasetId = Field(
        "msci_top25", description="Dataset used as the candidate stock universe"
    )
    holdings: list[str] = Field(
        min_length=1, description="Stocks currently held in the portfolio"
    )
    risk_aversion: float = Field(
        1.0,
        ge=0.1,
        le=5.0,
        description="Mean-variance risk aversion λ; higher values favor lower risk",
    )
    max_swaps: Literal[1, 2, 3] = Field(
        2, description="Maximum number of sequential one-for-one swaps"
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


class AdvisorSwap(BaseModel):
    sell_ticker: str
    buy_ticker: str
    utility_before: float
    utility_after: float
    local_optimum_ratio: float | None = None
    depth: int | None = None
    shots: int | None = None
    valid_fraction: float | None = None


class PortfolioMetrics(BaseModel):
    expected_return: float
    risk: float
    sharpe: float
    utility: float


class AdvisorPlan(BaseModel):
    algorithm: str
    current_tickers: list[str]
    recommended_tickers: list[str]
    swaps: list[AdvisorSwap]
    before: PortfolioMetrics
    after: PortfolioMetrics
    n_holdings: int
    weighting: Literal["equal"]
    max_swaps: Literal[1, 2, 3]


class AdvisorResponse(BaseModel):
    qaoa: AdvisorPlan
    classical: AdvisorPlan
    cache_hit: bool


class HealthResponse(BaseModel):
    status: str
    version: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    answer: str | None
