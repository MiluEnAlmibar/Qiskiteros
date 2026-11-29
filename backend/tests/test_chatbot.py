"""Tests for the optional OpenAI chatbot integration."""

from __future__ import annotations

import json
from typing import Self
from urllib.request import Request

from app import chatbot


def test_answer_question_returns_none_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    assert chatbot.answer_question("Explain QAOA") is None


def test_answer_question_uses_openai_responses_api(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class MockResponse:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {"output_text": "QAOA is a hybrid quantum optimization algorithm."}
            ).encode()

    def fake_urlopen(request: Request, timeout: int) -> MockResponse:
        captured["request"] = request
        captured["timeout"] = timeout
        return MockResponse()

    monkeypatch.setenv("OPENAI_KEY", "test-key")
    monkeypatch.setattr(chatbot, "urlopen", fake_urlopen)

    answer = chatbot.answer_question("Explain QAOA")

    request = captured["request"]
    assert isinstance(request, Request)
    assert request.data is not None
    body = json.loads(request.data)
    assert body["model"] == "gpt-6-luna"
    assert "investing" in body["instructions"].lower()
    assert "quantum mechanics" in body["instructions"].lower()
    assert body["input"] == "Explain QAOA"
    assert body["store"] is False
    assert request.get_header("Authorization") == "Bearer test-key"
    assert captured["timeout"] == 30
    assert answer == "QAOA is a hybrid quantum optimization algorithm."
