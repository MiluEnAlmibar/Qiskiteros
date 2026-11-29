"""Persistent cache for deterministic classical Advisor recommendations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from app import advisor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CACHE_DIR = DATA_DIR / "advisor_classical_cache"
QAOA_CACHE_DIR = DATA_DIR / "advisor_qaoa_cache"
ALGORITHM_VERSIONS = {"classical": 1, "qaoa": 1}
AdvisorAlgorithm = Literal["classical", "qaoa"]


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
    algorithm: AdvisorAlgorithm,
) -> str:
    payload = {
        "dataset_id": dataset_id,
        "tickers": tickers,
        "expected_returns": mu.tolist(),
        "covariance_matrix": cov.tolist(),
        "holdings": sorted(holdings),
        "max_swaps": max_swaps,
        "risk_aversion": risk_aversion,
        "algorithm_version": ALGORITHM_VERSIONS[algorithm],
    }
    if algorithm == "qaoa":
        payload["qaoa_settings"] = {
            "depth": advisor.DEPTH,
            "shots": advisor.SHOTS,
            "optimizer_shots": advisor.OPTIMIZER_SHOTS,
            "max_iterations": advisor.MAX_ITERATIONS,
            "statevector_max_qubits": advisor.STATEVECTOR_MAX_QUBITS,
            "mps_max_bond_dimension": advisor.MPS_MAX_BOND_DIMENSION,
        }
        payload["algorithm"] = algorithm
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _load_cache(
    cache_path: Path, cache_key: str, algorithm: AdvisorAlgorithm
) -> dict[str, Any]:
    name = "Classical" if algorithm == "classical" else "QAOA"
    if not cache_path.is_file():
        raise CacheUnavailableError(f"{name} Advisor cache entry is missing.")
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CacheUnavailableError(
            f"Unable to read {name} Advisor cache: {exc}"
        ) from exc
    if not isinstance(cache, dict) or cache.get("cache_key") != cache_key:
        raise CacheUnavailableError(f"{name} Advisor cache entry is stale.")
    result = cache.get("result")
    if not isinstance(result, dict):
        raise CacheUnavailableError(f"{name} Advisor cache result is invalid.")
    return result


def get_cached_or_compute_with_status(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> tuple[dict[str, Any], bool]:
    """Reuse or compute a classical recommendation and report cache hits."""
    cache_key = _cache_key(
        dataset_id, tickers, mu, cov, holdings, max_swaps, risk_aversion, "classical"
    )
    cache_path = CACHE_DIR / f"{dataset_id}_{cache_key}.json"
    try:
        return _load_cache(cache_path, cache_key, "classical"), True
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
    return result, False


def get_cached_or_compute(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> dict[str, Any]:
    result, _ = get_cached_or_compute_with_status(
        dataset_id, tickers, mu, cov, holdings, max_swaps, risk_aversion
    )
    return result


def get_cached_qaoa_or_compute_with_status(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> tuple[dict[str, Any], bool]:
    """Reuse or compute a QAOA recommendation and report cache hits."""
    cache_key = _cache_key(
        dataset_id, tickers, mu, cov, holdings, max_swaps, risk_aversion, "qaoa"
    )
    cache_path = QAOA_CACHE_DIR / f"{dataset_id}_{cache_key}.json"
    try:
        return _load_cache(cache_path, cache_key, "qaoa"), True
    except CacheUnavailableError:
        result = advisor.recommend(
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
    return result, False


def get_cached_qaoa_or_compute(
    dataset_id: str,
    tickers: list[str],
    mu: NDArray[np.float64],
    cov: NDArray[np.float64],
    holdings: list[str],
    max_swaps: int,
    risk_aversion: float,
) -> dict[str, Any]:
    result, _ = get_cached_qaoa_or_compute_with_status(
        dataset_id, tickers, mu, cov, holdings, max_swaps, risk_aversion
    )
    return result
