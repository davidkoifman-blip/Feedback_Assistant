"""Service settings, read once from environment variables (and ./.env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip()
    return values


@dataclass(frozen=True)
class Settings:
    # LLM backend: "groq" (any OpenAI-compatible API) or "mock" (load tests, no network)
    llm_backend: str = "mock"
    llm_base_url: str = "https://api.groq.com/openai/v1"
    llm_model: str = "openai/gpt-oss-120b"
    llm_api_key: str = ""
    llm_timeout_s: float = 120.0
    llm_attempts: int = 3  # attempts per review on invalid JSON
    llm_max_tokens: int = 8192
    # mock backend: latency of one call, seconds (log-normal around the median)
    mock_latency_median_s: float = 3.4
    mock_latency_sigma: float = 0.3
    # queue and workers
    workers: int = 8  # parallel LLM calls
    queue_max: int = 200  # jobs waiting; above this the API answers 503
    # input limits, as in task-reviewer
    max_task_chars: int = 30_000
    max_answer_chars: int = 100_000
    max_criteria: int = 50
    max_upload_bytes: int = 10 * 1024 * 1024
    db_path: str = "var/feedback.sqlite3"

    @classmethod
    def from_env(cls) -> Settings:
        env = {**_dotenv(Path.cwd() / ".env"), **os.environ}

        def get(name: str, default):
            raw = env.get(name)
            if raw is None or raw == "":
                return default
            return type(default)(raw)

        defaults = cls()
        return cls(
            llm_backend=get("LLM_BACKEND", defaults.llm_backend),
            llm_base_url=get("LLM_BASE_URL", defaults.llm_base_url),
            llm_model=get("LLM_MODEL", defaults.llm_model),
            llm_api_key=env.get("LLM_API_KEY") or env.get("GROQ_API_KEY", ""),
            llm_timeout_s=get("LLM_TIMEOUT_S", defaults.llm_timeout_s),
            llm_attempts=get("LLM_ATTEMPTS", defaults.llm_attempts),
            llm_max_tokens=get("LLM_MAX_TOKENS", defaults.llm_max_tokens),
            mock_latency_median_s=get(
                "MOCK_LATENCY_MEDIAN_S", defaults.mock_latency_median_s
            ),
            mock_latency_sigma=get("MOCK_LATENCY_SIGMA", defaults.mock_latency_sigma),
            workers=get("WORKERS", defaults.workers),
            queue_max=get("QUEUE_MAX", defaults.queue_max),
            max_task_chars=get("MAX_TASK_CHARS", defaults.max_task_chars),
            max_answer_chars=get("MAX_ANSWER_CHARS", defaults.max_answer_chars),
            max_criteria=get("MAX_CRITERIA", defaults.max_criteria),
            max_upload_bytes=get("MAX_UPLOAD_BYTES", defaults.max_upload_bytes),
            db_path=get("DB_PATH", defaults.db_path),
        )
