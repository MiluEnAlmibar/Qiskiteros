"""Optional OpenAI-backed educational chatbot."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from fastapi import HTTPException

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

logger = logging.getLogger(__name__)

OPENAI_MODEL = "gpt-6-luna"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

SYSTEM_PROMPT = """You are a concise, educational assistant.
Only answer questions about investing, financial concepts, quantum mechanics, or their intersection. If a question is outside that scope, politely say you can only help with those topics.
Do not give personalized financial advice, recommend specific securities or trades, promise returns, or claim to execute trades. Answer in the language used by the user."""

PORTFOLIO_CONTEXT_SKILL = """Context for this portfolio app:
- It compares equal-weight portfolios using estimated returns and risk from historical proxy data.
- Its advisor searches sequential one-for-one swaps using a mean-variance score and compares QAOA with a classical local search.
- QAOA runs in a Qiskit simulator; results are educational and in-sample, not forecasts or evidence of quantum hardware advantage.
- Explain these details only when relevant, and remind users that the app is not investment advice."""


def _extract_text(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None

    output_text = response.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    output = response.get("output")
    if not isinstance(output, list):
        return None

    parts = [
        item["text"]
        for message in output
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for item in message["content"]
        if isinstance(item, dict)
        and item.get("type") == "output_text"
        and isinstance(item.get("text"), str)
    ]
    answer = "\n".join(parts).strip()
    return answer or None


def answer_question(question: str) -> str | None:
    api_key = os.getenv("OPENAI_KEY", "").strip()
    if not api_key:
        return None

    request_body = json.dumps(
        {
            "model": OPENAI_MODEL,
            "instructions": f"{SYSTEM_PROMPT}\n\n{PORTFOLIO_CONTEXT_SKILL}",
            "input": question,
            "max_output_tokens": 500,
            "store": False,
        }
    ).encode("utf-8")
    request = Request(
        OPENAI_RESPONSES_URL,
        data=request_body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=30) as response:
            response_data = json.loads(response.read())
    except HTTPError as exc:
        logger.error("OpenAI chatbot returned HTTP %s", exc.code)
        raise HTTPException(
            status_code=502,
            detail=f"The chatbot service failed (HTTP {exc.code}).",
        ) from exc
    except (TimeoutError, URLError) as exc:
        logger.error("OpenAI chatbot request failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="The chatbot service is temporarily unavailable.",
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        logger.exception("OpenAI chatbot returned invalid JSON.")
        raise HTTPException(
            status_code=502,
            detail="The chatbot service returned an invalid response.",
        ) from exc

    answer = _extract_text(response_data)
    if answer is None:
        logger.error("OpenAI chatbot response contained no text.")
        raise HTTPException(
            status_code=502,
            detail="The chatbot service returned an empty response.",
        )
    return answer
