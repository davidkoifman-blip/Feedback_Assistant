"""HTTP API of the inference service.

Run:  uvicorn feedback_assistant.api:app --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError

from . import __version__
from .config import Settings
from .extract import ExtractionError, extract_text
from .jobs import ConflictError, NotFoundError, QueueFullError, ReviewService, Store
from .llm import make_client
from .schemas import (
    Criterion,
    DecisionRequest,
    Language,
    ReviewCreated,
    ReviewRequest,
    ReviewState,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = ReviewService(
            settings, Store(settings.db_path), make_client(settings)
        )
        await service.start()
        app.state.service = service
        yield
        await service.stop()
        service.store.close()

    app = FastAPI(
        title="Feedback Assistant",
        version=__version__,
        description="Drafts feedback for the teacher. Never publishes grades.",
        lifespan=lifespan,
    )

    def service() -> ReviewService:
        return app.state.service

    def check_limits(request: ReviewRequest) -> None:
        if len(request.task) > settings.max_task_chars:
            raise HTTPException(
                413, f"task longer than {settings.max_task_chars} chars"
            )
        if len(request.answer) > settings.max_answer_chars:
            raise HTTPException(
                413, f"answer longer than {settings.max_answer_chars} chars"
            )
        if len(request.criteria) > settings.max_criteria:
            raise HTTPException(413, f"more than {settings.max_criteria} criteria")

    def enqueue(request: ReviewRequest) -> JSONResponse:
        check_limits(request)
        try:
            review_id, position = service().submit(request)
        except QueueFullError:
            return JSONResponse(
                {"detail": "queue is full, retry later"},
                status_code=503,
                headers={"Retry-After": "10"},
            )
        body = ReviewCreated(id=review_id, status="queued", queue_position=position)
        return JSONResponse(
            body.model_dump(),
            status_code=202,
            headers={"Location": f"/v1/reviews/{review_id}"},
        )

    @app.get("/health", tags=["ops"])
    async def health() -> dict:
        """Liveness: the process answers."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    async def ready() -> JSONResponse:
        """Readiness: workers run and the queue has room."""
        svc = service()
        alive = sum(not t.done() for t in svc._workers)
        ok = alive == settings.workers and not svc.queue.full()
        return JSONResponse(
            {"ready": ok, "workers_alive": alive, "queue": svc.queue.qsize()},
            status_code=200 if ok else 503,
        )

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> dict:
        svc = service()
        return {
            "backend": settings.llm_backend,
            "model": settings.llm_model,
            "workers": settings.workers,
            "queue_size": svc.queue.qsize(),
            "queue_max": settings.queue_max,
            "reviews_by_status": svc.store.counts(),
            "decisions": svc.store.decision_counts(),
            **svc.metrics.snapshot(),
        }

    @app.post(
        "/v1/reviews",
        status_code=202,
        response_model=ReviewCreated,
        tags=["reviews"],
        responses={503: {"description": "queue is full"}},
    )
    async def create_review(request: ReviewRequest):
        """Queue a draft for a work given as text. Poll GET /v1/reviews/{id}."""
        return enqueue(request)

    @app.post(
        "/v1/reviews/upload",
        status_code=202,
        response_model=ReviewCreated,
        tags=["reviews"],
    )
    async def create_review_from_file(
        file: Annotated[UploadFile, File(description=".pdf, .txt or .md")],
        task: Annotated[str, Form()],
        criteria: Annotated[
            str, Form(description='JSON: [{"text": "...", "max_points": 1}]')
        ],
        language: Annotated[Language, Form()] = "ru",
        student_names: Annotated[
            str, Form(description="comma-separated, for masking only")
        ] = "",
    ):
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "file is too large")
        try:
            answer = extract_text(file.filename or "", data)
            parsed = TypeAdapter(list[Criterion]).validate_python(json.loads(criteria))
            request = ReviewRequest(
                task=task,
                criteria=parsed,
                answer=answer,
                language=language,
                student_names=[n for n in student_names.split(",") if n.strip()],
            )
        except ExtractionError as error:
            raise HTTPException(422, str(error)) from None
        except (json.JSONDecodeError, ValidationError) as error:
            raise HTTPException(422, f"invalid criteria: {error}") from None
        return enqueue(request)

    @app.get("/v1/reviews/{review_id}", response_model=ReviewState, tags=["reviews"])
    async def get_review(review_id: str):
        try:
            return service().state(review_id)
        except NotFoundError:
            raise HTTPException(404, "review not found") from None

    @app.post(
        "/v1/reviews/{review_id}/decision", response_model=ReviewState, tags=["reviews"]
    )
    async def decide(review_id: str, body: DecisionRequest):
        """Teacher's decision. Stored for pilot metrics; nothing is sent to Moodle."""
        try:
            return service().decide(
                review_id, body.decision, body.model_dump(exclude={"decision"})
            )
        except NotFoundError:
            raise HTTPException(404, "review not found") from None
        except ConflictError as error:
            raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from None

    return app


app = create_app()
