"""Load supported stock universes from the data directory."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATA_PATHS = {
    "synthetic": DATA_DIR / "stocks.json",
    "msci_top10": DATA_DIR / "stocks_msci_top10.json",
    "msci_top25": DATA_DIR / "stocks_msci_top25.json",
}


@lru_cache(maxsize=2)
def load_universe(dataset_id: str = "synthetic") -> dict[str, Any]:
    try:
        data_path = DATA_PATHS[dataset_id]
    except KeyError:
        raise ValueError(f"Unknown dataset: {dataset_id}") from None
    return json.loads(data_path.read_text())


@lru_cache(maxsize=2)
def get_arrays(
    dataset_id: str = "synthetic",
) -> tuple[list[str], NDArray[np.float64], NDArray[np.float64]]:
    """Return tickers, expected-return vector, and covariance matrix."""
    data = load_universe(dataset_id)
    tickers: list[str] = [s["ticker"] for s in data["stocks"]]
    mu = np.asarray(data["expected_returns"], dtype=np.float64)
    cov = np.asarray(data["covariance_matrix"], dtype=np.float64)
    return tickers, mu, cov


def get_stocks(dataset_id: str = "synthetic") -> list[dict[str, Any]]:
    return list(load_universe(dataset_id)["stocks"])
