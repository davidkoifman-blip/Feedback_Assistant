"""Request and response models of the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["ru", "en"]
Status = Literal["queued", "running", "done", "failed"]
Decision = Literal["accepted", "edited", "rejected"]


class Criterion(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=2_000)
    max_points: int = Field(default=1, gt=0, le=100)


class ReviewRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    task: str = Field(min_length=1, description="Assignment text")
    criteria: list[Criterion] = Field(min_length=1)
    answer: str = Field(min_length=1, description="Student work as text")
    language: Language = "ru"
    # Used only to mask the name in the texts; never sent to the model or stored.
    student_names: list[str] = Field(default_factory=list, max_length=5)


class ReviewCreated(BaseModel):
    id: str
    status: Status
    queue_position: int


class CriterionDraft(BaseModel):
    id: str
    criterion: str
    points: int | None
    max_points: int
    comment: str
    recommendations: list[str]


class Draft(BaseModel):
    strengths: list[str]
    criteria: list[CriterionDraft]
    recommendations: list[str]
    points_total: int | None
    max_points_total: int
    # The draft is never published to Moodle by the service.
    points_are_draft: Literal[True] = True


class DecisionRequest(BaseModel):
    decision: Decision
    final_feedback: str | None = Field(default=None, max_length=50_000)
    final_points: list[int] | None = None


class ReviewState(BaseModel):
    id: str
    status: Status
    language: Language
    model: str
    prompt_version: str
    created_at: datetime
    finished_at: datetime | None = None
    attempts: int = 0
    pii_masked: dict[str, int] = Field(default_factory=dict)
    draft: Draft | None = None
    error: str | None = None
    decision: Decision | None = None
