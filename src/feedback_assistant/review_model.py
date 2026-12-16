"""Prompt, JSON schema and parser of the main model.

Same prompt as the frozen HW3 run (experiments/hw3/review_model.py, prompt hash
25d797cba79d for the English variant). The service adds a Russian variant with the
same calibration rule and a user message built from structured criteria.
Origin: task-reviewer, branch llm_test (llm/feedback.py, schemas/analysis.py).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


class LLMInvalidResultError(Exception):
    """Model returned empty, non-JSON or structurally invalid feedback."""


_RUSSIAN_SYSTEM_PROMPT = """\
Вы помогаете преподавателю подготовить черновик рецензии на письменную работу.

Правила:
- Отвечайте только JSON-объектом, без текста вокруг и без markdown.
- Пишите по-русски.
- Не выдумывайте ФИО, группы и факты, которых нет в работе.
- Разберите критерии из свободного текста преподавателя.
- Если для критерия указана шкала, max_points — целое положительное число, \
points — целое от 0 до max_points включительно.
- Если шкалы нет или данных недостаточно, max_points и points должны быть null. \
Не ставьте 0 баллов из-за нехватки данных; объясните причину в comment.
- Замечания и рекомендации опираются на текст работы.

Формат:
{
  "strengths": ["сильная сторона"],
  "criteria": [
    {
      "id": "c1",
      "name": "краткое название критерия",
      "max_points": 5,
      "points": 4,
      "comment": "замечание по этому критерию",
      "recommendations": ["что улучшить"]
    }
  ],
  "recommendations": ["общая рекомендация"]
}
"""

_CALIBRATION = (
    "- Замечания и рекомендации опираются на текст работы.\n"
    "- Оценивайте как для работы учащегося: 1 — критерий выполнен на разумном уровне "
    "для задания; "
    "0 — только если он явно отсутствует или серьёзно нарушен. Не требуйте идеала."
)
_RU_WITH_CALIBRATION = _RUSSIAN_SYSTEM_PROMPT.replace(
    "- Замечания и рекомендации опираются на текст работы.", _CALIBRATION
)
# Same replacements as the HW3 v2 run: the English prompt and its hash are unchanged.
SYSTEM_PROMPT = _RU_WITH_CALIBRATION.replace(
    "- Пишите по-русски.", "- Write in English."
)
SYSTEM_PROMPTS = {"ru": _RU_WITH_CALIBRATION, "en": SYSTEM_PROMPT}


def prompt_version(language: str) -> str:
    """First 12 hex digits of SHA-256 of the system prompt, logged with every draft."""
    return hashlib.sha256(SYSTEM_PROMPTS[language].encode("utf-8")).hexdigest()[:12]


def build_messages(
    task: str, criteria: list[tuple[str, int]], answer: str, language: str
) -> list[dict[str, str]]:
    """Same user message as the HW3 main model: criteria get ids c1..cN."""
    criteria_text = "\n".join(
        f"c{i}. {text} (max_points: {max_points})"
        for i, (text, max_points) in enumerate(criteria, start=1)
    )
    user = (
        f"Task:\n{task}\n\n"
        f"Criteria (score every one; max_points is fixed, do not change it):\n"
        f"{criteria_text}\n\n"
        f"Student answer:\n{answer}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPTS[language]},
        {"role": "user", "content": user},
    ]


def _optional_int_score(value: Any) -> Any:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("Score fields must be integers, not booleans")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


class ModelCriterionReview(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=200)
    max_points: int | None = Field(default=None, gt=0, le=1_000)
    points: int | None = Field(default=None, ge=0, le=1_000)
    comment: str = Field(min_length=1, max_length=10_000)
    recommendations: list[str] = Field(default_factory=list)

    @field_validator("max_points", "points", mode="before")
    @classmethod
    def coerce_scores(cls, value: Any) -> Any:
        return _optional_int_score(value)

    @model_validator(mode="after")
    def points_follow_the_scale(self) -> Self:
        if self.max_points is None:
            if self.points is not None:
                raise ValueError(
                    "points require max_points extracted from the criteria"
                )
        elif self.points is not None and self.points > self.max_points:
            raise ValueError("points exceed max_points")
        return self


class ModelReview(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    strengths: list[str] = Field(default_factory=list, max_length=20)
    criteria: list[ModelCriterionReview] = Field(min_length=1, max_length=50)
    recommendations: list[str] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def unique_criterion_ids(self) -> Self:
        ids = [criterion.id for criterion in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("Criterion IDs must be unique")
        return self


def parse_model_review(content: str) -> ModelReview:
    """Parse and validate the model's JSON; errors must not echo submitted texts."""
    try:
        payload = json.loads(_extract_json_object(content))
        return ModelReview.model_validate(payload)
    except LLMInvalidResultError:
        raise
    except (json.JSONDecodeError, ValidationError, TypeError, ValueError):
        raise LLMInvalidResultError(
            "Model returned an invalid review structure"
        ) from None


def _extract_json_object(content: str) -> str:
    text = content.strip()
    if not text:
        raise LLMInvalidResultError("Model returned empty content")
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMInvalidResultError("Model returned non-JSON content")
    return text[start : end + 1]
