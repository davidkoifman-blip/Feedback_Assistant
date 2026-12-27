"""Job store (SQLite) and the asyncio queue with LLM workers.

A review takes seconds (one LLM call ~3.4 s, with retries up to tens of seconds),
so the API never waits for the model: it stores a job, puts it in a bounded queue
and answers 202. N workers take jobs and call the model; N bounds the parallel
load on the provider. A full queue answers 503 (backpressure) instead of piling up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from statistics import quantiles

from . import pii, review_model
from .config import Settings
from .llm import LLMCallError, LLMClient
from .schemas import CriterionDraft, Draft, ReviewRequest, ReviewState

log = logging.getLogger("feedback_assistant")

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    language TEXT NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    payload TEXT,            -- masked task/criteria/answer; cleared when done
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    pii_masked TEXT NOT NULL DEFAULT '{}',
    draft TEXT,
    error TEXT,
    llm_seconds REAL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    decision TEXT,
    decision_payload TEXT,
    decided_at TEXT
);
CREATE INDEX IF NOT EXISTS reviews_status ON reviews(status);
"""


class QueueFullError(Exception):
    pass


class NotFoundError(Exception):
    pass


class ConflictError(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    """Thin SQLite wrapper. Each call is one short statement in WAL mode (<1 ms),
    so it runs on the event loop; a production install would switch to Postgres."""

    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    def insert(self, row: dict) -> None:
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        self.db.execute(
            f"INSERT INTO reviews ({cols}) VALUES ({marks})", list(row.values())
        )

    def update(self, review_id: str, **fields) -> None:
        sets = ", ".join(f"{name} = ?" for name in fields)
        self.db.execute(
            f"UPDATE reviews SET {sets} WHERE id = ?", [*fields.values(), review_id]
        )

    def get(self, review_id: str) -> sqlite3.Row:
        row = self.db.execute(
            "SELECT * FROM reviews WHERE id = ?", (review_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(review_id)
        return row

    def unfinished(self) -> list[str]:
        rows = self.db.execute(
            "SELECT id FROM reviews WHERE status IN ('queued', 'running') "
            "ORDER BY created_at"
        )
        return [r["id"] for r in rows]

    def counts(self) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT status, COUNT(*) AS n FROM reviews GROUP BY status"
        )
        return {r["status"]: r["n"] for r in rows}

    def decision_counts(self) -> dict[str, int]:
        rows = self.db.execute(
            "SELECT decision, COUNT(*) AS n FROM reviews "
            "WHERE decision IS NOT NULL GROUP BY decision"
        )
        return {r["decision"]: r["n"] for r in rows}

    def close(self) -> None:
        self.db.close()


class Metrics:
    """In-process counters for /metrics (last 1000 jobs for latency quantiles)."""

    def __init__(self) -> None:
        self.started = time.time()
        self.rejected_queue_full = 0
        self.llm_errors = 0
        self.invalid_json = 0
        self.pii_blocked = 0
        self.queue_wait = deque(maxlen=1000)
        self.llm_time = deque(maxlen=1000)
        self.total_time = deque(maxlen=1000)

    @staticmethod
    def _q(values: deque) -> dict[str, float | None]:
        if len(values) < 2:
            only = round(values[0], 3) if values else None
            return {"p50": only, "p95": only}
        cuts = quantiles(values, n=20)
        return {"p50": round(cuts[9], 3), "p95": round(cuts[18], 3)}

    def snapshot(self) -> dict:
        return {
            "uptime_s": round(time.time() - self.started),
            "rejected_queue_full": self.rejected_queue_full,
            "llm_errors": self.llm_errors,
            "invalid_json_attempts": self.invalid_json,
            "pii_blocked": self.pii_blocked,
            "queue_wait_s": self._q(self.queue_wait),
            "llm_s": self._q(self.llm_time),
            "total_s": self._q(self.total_time),
        }


class ReviewService:
    def __init__(self, settings: Settings, store: Store, client: LLMClient) -> None:
        self.settings = settings
        self.store = store
        self.client = client
        self.metrics = Metrics()
        # Unbounded on purpose: queue_max limits new requests (queue_full), while
        # recovery after a restart must take back every unfinished job.
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self._workers: list[asyncio.Task] = []

    # --- lifecycle -------------------------------------------------------------
    async def start(self) -> None:
        for review_id in self.store.unfinished():  # recovery after a restart
            self.store.update(review_id, status="queued")
            self.queue.put_nowait(review_id)
        self._workers = [
            asyncio.create_task(self._worker(i), name=f"worker-{i}")
            for i in range(self.settings.workers)
        ]

    async def stop(self) -> None:
        for task in self._workers:
            task.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        await self.client.aclose()

    # --- API operations --------------------------------------------------------
    def queue_full(self) -> bool:
        return 0 < self.settings.queue_max <= self.queue.qsize()

    def submit(self, request: ReviewRequest) -> tuple[str, int]:
        if self.queue_full():
            self.metrics.rejected_queue_full += 1
            raise QueueFullError
        names = request.student_names
        task = pii.mask(request.task, names)
        answer = pii.mask(request.answer, names)
        rubric = [pii.mask(c.text, names) for c in request.criteria]
        counts: dict[str, int] = {}
        for result in (task, answer, *rubric):
            for kind, n in result.counts.items():
                counts[kind] = counts.get(kind, 0) + n
        criteria = [
            (masked.text, c.max_points)
            for masked, c in zip(rubric, request.criteria, strict=True)
        ]
        review_id = uuid.uuid4().hex
        self.store.insert(
            {
                "id": review_id,
                "status": "queued",
                "language": request.language,
                "model": self.settings.llm_model
                if self.settings.llm_backend != "mock"
                else "mock",
                "prompt_version": review_model.prompt_version(request.language),
                "payload": json.dumps(
                    {"task": task.text, "criteria": criteria, "answer": answer.text},
                    ensure_ascii=False,
                ),
                "created_at": _now(),
                "pii_masked": json.dumps(counts),
            }
        )
        self.queue.put_nowait(review_id)
        return review_id, self.queue.qsize()

    def state(self, review_id: str) -> ReviewState:
        row = self.store.get(review_id)
        return ReviewState(
            id=row["id"],
            status=row["status"],
            language=row["language"],
            model=row["model"],
            prompt_version=row["prompt_version"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            attempts=row["attempts"],
            pii_masked=json.loads(row["pii_masked"]),
            draft=Draft.model_validate_json(row["draft"]) if row["draft"] else None,
            error=row["error"],
            decision=row["decision"],
        )

    def decide(self, review_id: str, decision: str, payload: dict) -> ReviewState:
        row = self.store.get(review_id)
        if row["status"] != "done":
            raise ConflictError("the draft is not ready")
        if row["decision"] is not None:
            raise ConflictError("decision already recorded")
        if decision == "edited" and not payload.get("final_feedback"):
            raise ConflictError("an edited decision needs final_feedback")
        self.store.update(
            review_id,
            decision=decision,
            decision_payload=json.dumps(payload, ensure_ascii=False),
            decided_at=_now(),
        )
        return self.state(review_id)

    # --- worker ----------------------------------------------------------------
    async def _worker(self, index: int) -> None:
        while True:
            review_id = await self.queue.get()
            try:
                await self._process(review_id)
            except Exception:  # a bug in one job must not kill the worker
                log.exception("review %s crashed", review_id)
                self.store.update(
                    review_id,
                    status="failed",
                    error="internal error",
                    finished_at=_now(),
                )
            finally:
                self.queue.task_done()

    async def _process(self, review_id: str) -> None:
        row = self.store.get(review_id)
        created = datetime.fromisoformat(row["created_at"])
        started = datetime.now(UTC)
        self.metrics.queue_wait.append((started - created).total_seconds())
        self.store.update(review_id, status="running", started_at=started.isoformat())

        payload = json.loads(row["payload"])
        criteria = [(text, int(mx)) for text, mx in payload["criteria"]]
        messages = review_model.build_messages(
            payload["task"], criteria, payload["answer"], row["language"]
        )
        # Last guard before the text leaves the backend: e-mail, phone, id, initials.
        if pii.find_leaks(messages[-1]["content"]):
            self.metrics.pii_blocked += 1
            self._finish(review_id, started, error="personal data left after masking")
            return

        llm_seconds, tokens_in, tokens_out = 0.0, 0, 0
        last_error = "no attempts"
        for attempt in range(1, self.settings.llm_attempts + 1):
            content = None
            try:
                answer = await self.client.complete(messages)
                llm_seconds += answer.seconds
                tokens_in += answer.prompt_tokens
                tokens_out += answer.completion_tokens
                content = answer.content
            except LLMCallError as error:
                self.metrics.llm_errors += 1
                last_error = str(error)
                content = error.failed_generation or None  # Groq json_validate_failed
            if content is not None:
                try:
                    draft = _to_draft(
                        review_model.parse_model_review(content), criteria
                    )
                except review_model.LLMInvalidResultError as error:
                    self.metrics.invalid_json += 1
                    last_error = str(error)
                else:
                    self.metrics.llm_time.append(llm_seconds)
                    self._finish(
                        review_id,
                        started,
                        draft=draft,
                        attempts=attempt,
                        llm_seconds=llm_seconds,
                        tokens=(tokens_in, tokens_out),
                    )
                    return
            log.warning(
                "review %s attempt %d failed: %s", review_id, attempt, last_error
            )
        self._finish(
            review_id,
            started,
            error=last_error,
            attempts=self.settings.llm_attempts,
            llm_seconds=llm_seconds,
            tokens=(tokens_in, tokens_out),
        )

    def _finish(
        self,
        review_id: str,
        started: datetime,
        draft: Draft | None = None,
        error: str | None = None,
        attempts: int = 0,
        llm_seconds: float = 0.0,
        tokens: tuple[int, int] = (0, 0),
    ) -> None:
        finished = datetime.now(UTC)
        created = datetime.fromisoformat(self.store.get(review_id)["created_at"])
        self.metrics.total_time.append((finished - created).total_seconds())
        self.store.update(
            review_id,
            status="done" if draft else "failed",
            draft=draft.model_dump_json() if draft else None,
            error=error,
            attempts=attempts,
            finished_at=finished.isoformat(),
            llm_seconds=round(llm_seconds, 3),
            prompt_tokens=tokens[0],
            completion_tokens=tokens[1],
            payload=None,  # the masked student text is not kept after the job
        )
        # Log numbers only, never texts.
        log.info(
            "review %s %s attempts=%d llm=%.2fs tokens=%d/%d total=%.2fs",
            review_id,
            "done" if draft else "failed",
            attempts,
            llm_seconds,
            tokens[0],
            tokens[1],
            (finished - started).total_seconds(),
        )


def _to_draft(
    review: review_model.ModelReview, criteria: list[tuple[str, int]]
) -> Draft:
    """Map c1..cN back to the rubric; a missing criterion makes the answer invalid."""
    by_id = {c.id: c for c in review.criteria}
    items = []
    for i, (text, max_points) in enumerate(criteria, start=1):
        got = by_id.get(f"c{i}")
        if got is None:
            raise review_model.LLMInvalidResultError("criterion missing in the answer")
        points = got.points
        if points is not None and points > max_points:
            raise review_model.LLMInvalidResultError("points exceed the rubric scale")
        items.append(
            CriterionDraft(
                id=f"c{i}",
                criterion=text,
                points=points,
                max_points=max_points,
                comment=got.comment,
                recommendations=got.recommendations,
            )
        )
    scored = [c.points for c in items]
    return Draft(
        strengths=review.strengths,
        criteria=items,
        recommendations=review.recommendations,
        points_total=None if None in scored else sum(scored),
        max_points_total=sum(mx for _, mx in criteria),
    )
