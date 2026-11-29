"""API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app import qaoa
from app.main import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_endpoint_returns_local_fallback_signal(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    response = client.post("/api/chat", json={"question": "Explain QAOA"})

    assert response.status_code == 200
    assert response.json() == {"answer": None}


def test_chat_endpoint_rejects_empty_question() -> None:
    response = client.post("/api/chat", json={"question": "   "})

    assert response.status_code == 422


def test_universe() -> None:
    response = client.get("/api/universe")
    assert response.status_code == 200
    body = response.json()
    assert len(body["tickers"]) == 10
    assert len(body["expected_returns"]) == 10
    assert len(body["covariance_matrix"]) == 10
    assert len(body["covariance_matrix"][0]) == 10
    assert len(body["stocks"]) == 10


def test_msci_top10_universe() -> None:
    response = client.get("/api/universe?dataset_id=msci_top10")
    assert response.status_code == 200
    body = response.json()
    assert body["tickers"] == [
        "AAPL",
        "XOM",
        "MSFT",
        "WMT",
        "AMZN",
        "BRK-B",
        "CVX",
        "JNJ",
        "NESN.SW",
        "PG",
    ]
    assert len(body["covariance_matrix"]) == 10
    assert len(body["covariance_matrix"][0]) == 10


def test_msci_top25_universe() -> None:
    response = client.get("/api/universe?dataset_id=msci_top25")
    assert response.status_code == 200
    body = response.json()
    assert len(body["tickers"]) == 25
    assert body["tickers"][:10] == [
        "AAPL",
        "XOM",
        "MSFT",
        "WMT",
        "AMZN",
        "BRK-B",
        "CVX",
        "JNJ",
        "NESN.SW",
        "PG",
    ]
    assert len(body["covariance_matrix"]) == 25
    assert len(body["covariance_matrix"][0]) == 25


def test_optimize_markowitz() -> None:
    response = client.post(
        "/api/optimize/markowitz",
        json={"n_select": 5, "selection": "exact", "weighting": "equal"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "markowitz"
    assert len(body["tickers"]) == 5
    assert len(body["weights"]) == 5
    assert abs(sum(body["weights"].values()) - 1.0) < 1e-6
    assert body["weighting"] == "equal"
    assert all(weight == 0.2 for weight in body["weights"].values())
    assert body["risk"] > 0.0


def test_optimize_markowitz_msci_top10() -> None:
    response = client.post(
        "/api/optimize/markowitz",
        json={"dataset_id": "msci_top10", "n_select": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body["tickers"]) <= {
        "AAPL",
        "XOM",
        "MSFT",
        "WMT",
        "AMZN",
        "BRK-B",
        "CVX",
        "JNJ",
        "NESN.SW",
        "PG",
    }
    assert all(weight == 0.2 for weight in body["weights"].values())


def test_optimize_markowitz_msci_top25_uses_cache() -> None:
    response = client.post(
        "/api/optimize/markowitz",
        json={"dataset_id": "msci_top25", "n_select": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "markowitz"
    assert len(body["tickers"]) == 5
    assert len(body["weights"]) == 5
    assert abs(sum(body["weights"].values()) - 1.0) < 1e-6
    assert all(weight == 0.2 for weight in body["weights"].values())


def test_optimize_markowitz_invalid_k() -> None:
    response = client.post("/api/optimize/markowitz", json={"n_select": 99})
    assert response.status_code == 422


def test_optimizer_apis_reject_unequal_allocations() -> None:
    markowitz_response = client.post(
        "/api/optimize/markowitz",
        json={"n_select": 5, "weighting": "markowitz"},
    )
    qaoa_response = client.post(
        "/api/optimize/qaoa",
        json={"n_select": 5, "weighting": "markowitz"},
    )
    assert markowitz_response.status_code == 422
    assert qaoa_response.status_code == 422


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
    assert body["weighting"] == "equal"
    assert all(weight == 0.2 for weight in body["weights"].values())
    assert 0.0 <= body["valid_fraction"] <= 1.0
    assert 0.0 <= body["approximation_ratio"] <= 1.0


def test_qaoa_uses_msci_top10_precomputed_result() -> None:
    response = client.post(
        "/api/optimize/qaoa",
        json={"dataset_id": "msci_top10", "n_select": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "qaoa"
    assert len(body["tickers"]) == 5
    assert body["shots"] == 4096
    assert body["weighting"] == "equal"
    assert all(weight == 0.2 for weight in body["weights"].values())


def test_qaoa_uses_msci_top25_precomputed_result() -> None:
    response = client.post(
        "/api/optimize/qaoa",
        json={"dataset_id": "msci_top25", "n_select": 5},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "qaoa"
    assert len(body["tickers"]) == 5
    assert body["depth"] == 1
    assert body["shots"] == 4096
    assert body["weighting"] == "equal"
    assert all(weight == 0.2 for weight in body["weights"].values())


def test_qaoa_accepts_non_default_risk_aversion(monkeypatch) -> None:
    calls = []

    def fake_get_cached_or_compute(dataset_id, risk_aversion):
        calls.append((dataset_id, risk_aversion))
        result = qaoa.load_default_cache(dataset_id)
        return {**result, "risk_aversion": risk_aversion}

    monkeypatch.setattr(
        "app.main.qaoa.get_cached_or_compute", fake_get_cached_or_compute
    )
    response = client.post(
        "/api/optimize/qaoa",
        json={"dataset_id": "msci_top10", "risk_aversion": 2.5},
    )

    assert response.status_code == 200
    assert response.json()["risk_aversion"] == 2.5
    assert calls == [("msci_top10", 2.5)]


def test_qaoa_rejects_unsupported_settings() -> None:
    response = client.post("/api/optimize/qaoa", json={"n_select": 4})
    assert response.status_code == 422


def test_advisor_rejects_duplicate_or_unknown_holdings() -> None:
    duplicate = client.post(
        "/api/advisor",
        json={"dataset_id": "msci_top10", "holdings": ["AAPL", "AAPL"]},
    )
    unknown = client.post(
        "/api/advisor",
        json={"dataset_id": "msci_top10", "holdings": ["NOT-A-STOCK"]},
    )

    assert duplicate.status_code == 422
    assert "duplicate" in duplicate.json()["detail"]
    assert unknown.status_code == 422
    assert "not in the selected dataset" in unknown.json()["detail"]


def test_advisor_returns_equal_weight_swap_recommendations(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr("app.main.advisor_cache.CACHE_DIR", tmp_path)
    monkeypatch.setattr("app.main.advisor_cache.QAOA_CACHE_DIR", tmp_path)
    received_settings = []

    def fake_plan(tickers, mu, cov, holdings, max_swaps, risk_aversion):
        received_settings.append((max_swaps, risk_aversion))
        return {
            "algorithm": "qaoa_feasible_swap",
            "current_tickers": holdings,
            "recommended_tickers": ["AAPL", "MSFT"],
            "swaps": [
                {
                    "sell_ticker": "XOM",
                    "buy_ticker": "MSFT",
                    "utility_before": 0.1,
                    "utility_after": 0.2,
                    "local_optimum_ratio": 0.9,
                    "depth": 1,
                    "shots": 1024,
                    "valid_fraction": 1.0,
                }
            ],
            "before": {
                "expected_return": 0.1,
                "risk": 0.2,
                "sharpe": 0.5,
                "utility": 0.1,
            },
            "after": {
                "expected_return": 0.3,
                "risk": 0.2,
                "sharpe": 1.5,
                "utility": 0.2,
            },
            "n_holdings": 2,
            "weighting": "equal",
            "max_swaps": max_swaps,
        }

    def fake_classical(tickers, mu, cov, holdings, max_swaps, risk_aversion):
        plan = fake_plan(tickers, mu, cov, holdings, max_swaps, risk_aversion)
        plan["algorithm"] = "classical_exact_swap_search"
        plan["swaps"] = [
            {
                "sell_ticker": "XOM",
                "buy_ticker": "MSFT",
                "utility_before": 0.1,
                "utility_after": 0.2,
            }
        ]
        return plan

    monkeypatch.setattr("app.main.advisor.recommend", fake_plan)
    monkeypatch.setattr("app.main.advisor.recommend_classical", fake_classical)
    response = client.post(
        "/api/advisor",
        json={
            "dataset_id": "msci_top10",
            "holdings": ["XOM", "AAPL"],
            "max_swaps": 3,
            "risk_aversion": 2.5,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["qaoa"]["algorithm"] == "qaoa_feasible_swap"
    assert body["classical"]["algorithm"] == "classical_exact_swap_search"
    assert body["qaoa"]["weighting"] == body["classical"]["weighting"] == "equal"
    assert body["qaoa"]["max_swaps"] == body["classical"]["max_swaps"] == 3
    assert body["qaoa"]["swaps"][0]["sell_ticker"] == "XOM"
    assert body["classical"]["swaps"][0]["buy_ticker"] == "MSFT"
    assert body["cache_hit"] is False

    cached_response = client.post(
        "/api/advisor",
        json={
            "dataset_id": "msci_top10",
            "holdings": ["XOM", "AAPL"],
            "max_swaps": 3,
            "risk_aversion": 2.5,
        },
    )
    assert cached_response.status_code == 200
    assert cached_response.json()["cache_hit"] is True
    assert received_settings == [(3, 2.5), (3, 2.5)]


def test_advisor_rejects_out_of_range_parameters() -> None:
    invalid_swaps = client.post(
        "/api/advisor",
        json={"holdings": ["AAPL"], "max_swaps": 4},
    )
    invalid_risk_aversion = client.post(
        "/api/advisor",
        json={"holdings": ["AAPL"], "risk_aversion": 5.1},
    )

    assert invalid_swaps.status_code == 422
    assert invalid_risk_aversion.status_code == 422
