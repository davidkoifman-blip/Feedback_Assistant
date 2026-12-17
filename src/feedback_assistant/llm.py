"""LLM clients: an OpenAI-compatible HTTP client (Groq, YandexGPT via its
OpenAI-compatible endpoint, vLLM) and a mock for load tests.

Both return the raw text of the model answer and usage; parsing and retries on
invalid JSON live in the worker (jobs.py), so they work the same for any backend.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import Settings


@dataclass
class LLMAnswer:
    content: str
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMCallError(Exception):
    """Provider refused or failed; `failed_generation` keeps the rejected output."""

    def __init__(self, message: str, status: int = 0, failed_generation: str = ""):
        super().__init__(message)
        self.status = status
        self.failed_generation = failed_generation


class LLMClient(Protocol):
    async def complete(self, messages: list[dict[str, str]]) -> LLMAnswer: ...

    async def aclose(self) -> None: ...


class OpenAICompatibleClient:
    RETRY_STATUSES = (429, 500, 502, 503, 504)
    MAX_RATE_LIMIT_RETRIES = 4

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key:
            raise RuntimeError("LLM_API_KEY (or GROQ_API_KEY) is not set")
        self._settings = settings
        self._http = httpx.AsyncClient(
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_s,
            headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        )

    async def complete(self, messages: list[dict[str, str]]) -> LLMAnswer:
        payload = {
            "model": self._settings.llm_model,
            "messages": messages,
            "temperature": 0.0,
            "max_completion_tokens": self._settings.llm_max_tokens,
            "response_format": {"type": "json_object"},
        }
        started = time.monotonic()
        for attempt in range(self.MAX_RATE_LIMIT_RETRIES + 1):
            try:
                response = await self._http.post("/chat/completions", json=payload)
            except httpx.HTTPError as error:
                raise LLMCallError(f"network error: {type(error).__name__}") from None
            if (
                response.status_code not in self.RETRY_STATUSES
                or attempt == self.MAX_RATE_LIMIT_RETRIES
            ):
                break
            wait = float(response.headers.get("retry-after", 2**attempt))
            await asyncio.sleep(min(wait, 30.0))
        if response.status_code >= 400:
            try:
                error = response.json().get("error", {})
            except ValueError:
                error = {}
            raise LLMCallError(
                f"HTTP {response.status_code}: {error.get('code') or 'error'}",
                status=response.status_code,
                failed_generation=error.get("failed_generation") or "",
            )
        body = response.json()
        usage = body.get("usage") or {}
        return LLMAnswer(
            content=body["choices"][0]["message"].get("content") or "",
            seconds=time.monotonic() - started,
            prompt_tokens=usage.get("prompt_tokens") or 0,
            completion_tokens=usage.get("completion_tokens") or 0,
        )

    async def aclose(self) -> None:
        await self._http.aclose()


class MockClient:
    """Answers a valid review after a log-normal delay (median from eval_v6: 3.4 s).

    Used for load tests of the service itself: queue, workers, storage, API.
    The real provider limit (tokens per minute) is accounted for separately.
    """

    def __init__(self, settings: Settings) -> None:
        self._median = settings.mock_latency_median_s
        self._sigma = settings.mock_latency_sigma

    async def complete(self, messages: list[dict[str, str]]) -> LLMAnswer:
        delay = self._median * random.lognormvariate(0.0, self._sigma)
        await asyncio.sleep(delay)
        user = messages[-1]["content"]
        n = sum(1 for line in user.splitlines() if line[:1] == "c" and ". " in line)
        review = {
            "strengths": ["The answer follows the task."],
            "criteria": [
                {
                    "id": f"c{i}",
                    "name": f"criterion {i}",
                    "max_points": 1,
                    "points": 1,
                    "comment": "Mock comment.",
                    "recommendations": [],
                }
                for i in range(1, max(n, 1) + 1)
            ],
            "recommendations": ["Mock recommendation."],
        }
        return LLMAnswer(
            content=json.dumps(review),
            seconds=delay,
            prompt_tokens=1003,
            completion_tokens=1243,
        )

    async def aclose(self) -> None:
        return None


def make_client(settings: Settings) -> LLMClient:
    if settings.llm_backend == "mock":
        return MockClient(settings)
    if settings.llm_backend in ("groq", "openai"):
        return OpenAICompatibleClient(settings)
    raise RuntimeError(f"unknown LLM_BACKEND: {settings.llm_backend}")
