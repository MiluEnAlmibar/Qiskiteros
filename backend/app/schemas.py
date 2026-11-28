"""Pydantic request/response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MarkowitzRequest(BaseModel):
    n_select: int = Field(5, ge=1, description="How many stocks to pick")
    risk_aversion: float = Field(
        1.0, gt=0, description="λ in the mean-variance objective"
    )
    weighting: Literal["equal", "markowitz"] = Field(
        "markowitz",
        description="How to weight the selected subset",
    )
    selection: Literal["topk", "exact"] = Field(
        "exact",
        description="topk = continuous solution, keep k largest; exact = best k-subset",
    )


class QAOARequest(BaseModel):
    n_select: int = Field(5, ge=1, description="How many stocks to pick")
    risk_aversion: float = Field(
        1.0, gt=0, description="Risk aversion in the mean-variance objective"
    )
    weighting: Literal["equal", "markowitz"] = Field(
        "markowitz",
        description="How to weight the selected subset",
    )
    selection: Literal["topk", "exact"] = Field(
        "exact",
        description="Selection mode; the cached QAOA result supports exact selection",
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
