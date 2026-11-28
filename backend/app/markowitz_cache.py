"""Precomputed classical optimizer results for the historical top-25 universe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from app import markowitz
from app.universe import get_arrays

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_PATHS = {"msci_top25": DATA_DIR / "markowitz_msci_top25.json"}
DEFAULT_SETTINGS = {
    "n_select": 5,
    "risk_aversion": 1.0,
    "weighting": "equal",
    "selection": "exact",
}


class CacheUnavailableError(RuntimeError):
    """Raised when the precomputed optimizer result is missing or stale."""


def _fingerprint(tickers: list[str], mu: np.ndarray, cov: np.ndarray) -> str:
    payload = {
        "tickers": tickers,
        "expected_returns": mu.tolist(),
        "covariance_matrix": cov.tolist(),
        "settings": DEFAULT_SETTINGS,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def precompute_default(dataset_id: str = "msci_top25") -> dict[str, Any]:
    """Run the exact Markowitz optimizer once and cache its default result."""
    tickers, mu, cov = get_arrays(dataset_id)
    result = markowitz.optimize(
        mu,
        cov,
        k=DEFAULT_SETTINGS["n_select"],
        risk_aversion=DEFAULT_SETTINGS["risk_aversion"],
        weighting=DEFAULT_SETTINGS["weighting"],
        selection=DEFAULT_SETTINGS["selection"],
    )
    selected = [tickers[index] for index in result["indices"]]
    response = {
        "algorithm": "markowitz",
        "tickers": selected,
        "weights": {
            ticker: round(float(weight), 6)
            for ticker, weight in zip(selected, result["weights"], strict=True)
        },
        "expected_return": round(result["expected_return"], 6),
        "risk": round(result["risk"], 6),
        "sharpe": round(result["sharpe"], 6),
        "utility": round(result["utility"], 6),
        **DEFAULT_SETTINGS,
    }
    cache = {
        "dataset_id": dataset_id,
        "fingerprint": _fingerprint(tickers, mu, cov),
        "settings": DEFAULT_SETTINGS,
        "result": response,
    }
    output_path = CACHE_PATHS[dataset_id]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(cache, indent=2) + "\n")
    return cache


def load_default_cache(dataset_id: str = "msci_top25") -> dict[str, Any]:
    """Return a cached result only if it matches the selected stock universe."""
    cache_path = CACHE_PATHS[dataset_id]
    if not cache_path.is_file():
        raise CacheUnavailableError(
            f"Markowitz cache for {dataset_id!r} is missing; "
            "run `uv run python -m app.markowitz_cache` in backend."
        )
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheUnavailableError(
            f"Unable to read Markowitz cache for {dataset_id!r}: {exc}"
        ) from exc

    tickers, mu, cov = get_arrays(dataset_id)
    if (
        cache.get("dataset_id") != dataset_id
        or cache.get("fingerprint") != _fingerprint(tickers, mu, cov)
    ):
        raise CacheUnavailableError(
            f"Markowitz cache does not match dataset {dataset_id!r}; "
            "regenerate it with `uv run python -m app.markowitz_cache` in backend."
        )
    return cache["result"]


if __name__ == "__main__":
    cache = precompute_default()
    result = cache["result"]
    print(f"Wrote {CACHE_PATHS['msci_top25']}")
    print(f"Markowitz selected: {', '.join(result['tickers'])}")
