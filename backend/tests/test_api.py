"""API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_universe() -> None:
    response = client.get("/api/universe")
    assert response.status_code == 200
    body = response.json()
    assert len(body["tickers"]) == 10
    assert len(body["expected_returns"]) == 10
    assert len(body["covariance_matrix"]) == 10
    assert len(body["covariance_matrix"][0]) == 10
    assert len(body["stocks"]) == 10


def test_optimize_markowitz() -> None:
    response = client.post(
        "/api/optimize/markowitz",
        json={"n_select": 5, "selection": "exact", "weighting": "markowitz"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "markowitz"
    assert len(body["tickers"]) == 5
    assert len(body["weights"]) == 5
    assert abs(sum(body["weights"].values()) - 1.0) < 1e-6
    assert body["risk"] > 0.0


def test_optimize_markowitz_invalid_k() -> None:
    response = client.post("/api/optimize/markowitz", json={"n_select": 99})
    assert response.status_code == 422


def test_qaoa_uses_precomputed_result() -> None:
    response = client.post("/api/optimize/qaoa", json={"n_select": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "qaoa"
    assert len(body["tickers"]) == 5
    assert len(body["weights"]) == 5
    assert abs(sum(body["weights"].values()) - 1.0) < 1e-6
    assert body["depth"] == 2
    assert body["shots"] == 4096
    assert 0.0 <= body["valid_fraction"] <= 1.0
    assert 0.0 <= body["approximation_ratio"] <= 1.0


def test_qaoa_rejects_unsupported_settings() -> None:
    response = client.post("/api/optimize/qaoa", json={"n_select": 4})
    assert response.status_code == 422
