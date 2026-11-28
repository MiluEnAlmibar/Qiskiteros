"""Persistent cache for deterministic classical Advisor recommendations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from app import advisor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_DIR = DATA_DIR / "advisor_classical_cache"
ALGORITHM_VERSION = 1


class CacheUnavailableError(RuntimeError):
    """Raised when an Advisor cache entry is missing or invalid."""


def _cache_key(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> str:
    payload = {
        "dataset_id": dataset_id,
        "tickers": tickers,
        "expected_returns": mu.tolist(),
        "covariance_matrix": cov.tolist(),
        "holdings": sorted(holdings),
        "max_swaps": max_swaps,
        "risk_aversion": risk_aversion,
        "algorithm_version": ALGORITHM_VERSION,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_cache(cache_path: Path, cache_key: str) -> dict[str, Any]:
    if not cache_path.is_file():
        raise CacheUnavailableError("Classical Advisor cache entry is missing.")
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheUnavailableError(
            f"Unable to read classical Advisor cache: {exc}"
        ) from exc
    if not isinstance(cache, dict) or cache.get("cache_key") != cache_key:
        raise CacheUnavailableError("Classical Advisor cache entry is stale.")
    result = cache.get("result")
    if not isinstance(result, dict):
        raise CacheUnavailableError("Classical Advisor cache result is invalid.")
    return result


def get_cached_or_compute(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> dict[str, Any]:
    """Reuse a matching classical recommendation or compute and persist it."""
    cache_key = _cache_key(
        dataset_id, tickers, mu, cov, holdings, max_swaps, risk_aversion
    )
    cache_path = CACHE_DIR / f"{dataset_id}_{cache_key}.json"
    try:
        return _load_cache(cache_path, cache_key)
    except CacheUnavailableError:
        result = advisor.recommend_classical(
            tickers,
            mu,
            cov,
            holdings=holdings,
            max_swaps=max_swaps,
            risk_aversion=risk_aversion,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"cache_key": cache_key, "result": result}, indent=2) + "\n"
    )
    return result
