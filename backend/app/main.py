"""FastAPI entry point for the quantum portfolio backend."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app import (
    __version__,
    advisor,
    advisor_cache,
    chatbot,
    markowitz,
    markowitz_cache,
    qaoa,
    universe,
)
from app.schemas import (
    AdvisorPlan,
    AdvisorRequest,
    AdvisorResponse,
    ChatRequest,
    ChatResponse,
    DatasetId,
    HealthResponse,
    MarkowitzRequest,
    OptimizeResponse,
    QAOAOptimizeResponse,
    QAOARequest,
    StockInfo,
    UniverseResponse,
)

app = FastAPI(
    title="Quantum Portfolio Backend",
    description="Optimization API for the stock-picking game.",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__)


@app.post("/api/chat", response_model=ChatResponse)
def ask_chatbot(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")
    return ChatResponse(answer=chatbot.answer_question(question))


@app.get("/api/universe", response_model=UniverseResponse)
def get_universe(dataset_id: DatasetId = "synthetic") -> UniverseResponse:
    tickers, mu, cov = universe.get_arrays(dataset_id)
    stocks = universe.get_stocks(dataset_id)
    return UniverseResponse(
        tickers=tickers,
        expected_returns=[float(x) for x in mu],
        risks=[float(cov[i, i] ** 0.5) for i in range(len(tickers))],
        covariance_matrix=[[float(v) for v in row] for row in cov],
        stocks=[
            StockInfo(
                ticker=s["ticker"],
                company=s["company"],
                sector=s["sector"],
                expected_return=s["expected_return"],
                risk=s["risk"],
            )
            for s in stocks
        ],
    )


@app.post("/api/advisor", response_model=AdvisorResponse)
def optimize_advisor(request: AdvisorRequest) -> AdvisorResponse:
    tickers, mu, cov = universe.get_arrays(request.dataset_id)
    try:
        qaoa_result, qaoa_cache_hit = advisor_cache.get_cached_qaoa_or_compute_with_status(
            request.dataset_id,
            tickers=tickers,
            mu=mu,
            cov=cov,
            holdings=request.holdings,
            max_swaps=request.max_swaps,
            risk_aversion=request.risk_aversion,
        )
        classical_result, classical_cache_hit = advisor_cache.get_cached_or_compute_with_status(
            request.dataset_id,
            tickers,
            mu,
            cov,
            holdings=request.holdings,
            max_swaps=request.max_swaps,
            risk_aversion=request.risk_aversion,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except advisor.AdvisorError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Unable to save Advisor cache: {exc}",
        ) from exc
    return AdvisorResponse(
        qaoa=AdvisorPlan.model_validate(qaoa_result),
        classical=AdvisorPlan.model_validate(classical_result),
        cache_hit=qaoa_cache_hit and classical_cache_hit,
    )


@app.post("/api/optimize/markowitz", response_model=OptimizeResponse)
def optimize_markowitz(request: MarkowitzRequest) -> OptimizeResponse:
    if (
        request.dataset_id == "msci_top25"
        and request.n_select == markowitz_cache.DEFAULT_SETTINGS["n_select"]
        and request.risk_aversion
        == markowitz_cache.DEFAULT_SETTINGS["risk_aversion"]
        and request.weighting == markowitz_cache.DEFAULT_SETTINGS["weighting"]
        and request.selection == markowitz_cache.DEFAULT_SETTINGS["selection"]
    ):
        try:
            return OptimizeResponse(
                **markowitz_cache.load_default_cache(request.dataset_id)
            )
        except markowitz_cache.CacheUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    tickers, mu, cov = universe.get_arrays(request.dataset_id)
    try:
        result: dict[str, Any] = markowitz.optimize(
            mu,
            cov,
            k=request.n_select,
            risk_aversion=request.risk_aversion,
            weighting=request.weighting,
            selection=request.selection,
        )
    except markowitz.OptimizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    selected = [tickers[i] for i in result["indices"]]
    weights = {
        ticker: round(float(w), 6)
        for ticker, w in zip(selected, result["weights"], strict=True)
    }
    return OptimizeResponse(
        algorithm="markowitz",
        tickers=selected,
        weights=weights,
        expected_return=round(result["expected_return"], 6),
        risk=round(result["risk"], 6),
        sharpe=round(result["sharpe"], 6),
        utility=round(result["utility"], 6),
        n_select=request.n_select,
        selection=request.selection,
        weighting=request.weighting,
        risk_aversion=request.risk_aversion,
    )


@app.post("/api/optimize/qaoa", response_model=QAOAOptimizeResponse)
def optimize_qaoa(request: QAOARequest) -> QAOAOptimizeResponse:
    try:
        result = qaoa.get_cached_or_compute(
            request.dataset_id,
            risk_aversion=request.risk_aversion,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"QAOA could not produce a result: {exc}",
        ) from exc
    return QAOAOptimizeResponse(**result)
