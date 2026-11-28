"""Load the fictional stock universe from data/stocks.json."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "stocks.json"


@lru_cache(maxsize=1)
def load_universe() -> dict[str, Any]:
    return json.loads(DATA_PATH.read_text())


@lru_cache(maxsize=1)
def get_arrays() -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    """Return tickers, expected-return vector, and covariance matrix."""
    data = load_universe()
    tickers: list[str] = [s["ticker"] for s in data["stocks"]]
    mu = np.asarray(data["expected_returns"], dtype=np.float64)
    cov = np.asarray(data["covariance_matrix"], dtype=np.float64)
    return tickers, mu, cov


def get_stocks() -> list[dict[str, Any]]:
    return list(load_universe()["stocks"])
