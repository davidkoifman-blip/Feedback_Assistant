"""Masking of personal data before a text leaves the backend for the LLM.

Rule-based, on purpose: it is predictable and cheap. It masks e-mails, phone
numbers, Moodle-like logins and ids, Russian "Фамилия И.О." initials and the names
the caller passes explicitly (the student name known from Moodle). It does not
find arbitrary names inside the text; that limit is written in the design doc.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(
    r"(?<![\w])(?:\+7|8|\+\d{1,3})[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)"
)
# Иванов И.И. / Иванов И. И. / И.И. Иванов
INITIALS = re.compile(
    r"\b[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.|"
    r"\b[А-ЯЁ]\.\s?[А-ЯЁ]\.\s?[А-ЯЁ][а-яё]+"
)
STUDENT_ID = re.compile(r"(?i)\b(?:id|isu|ису|login|логин)\s*[:№#]?\s*\d{4,}\b")


@dataclass
class MaskResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def mask(text: str, names: list[str] | None = None) -> MaskResult:
    counts: dict[str, int] = {}

    def sub(kind: str, pattern: re.Pattern[str], placeholder: str, value: str) -> str:
        value, n = pattern.subn(placeholder, value)
        if n:
            counts[kind] = counts.get(kind, 0) + n
        return value

    text = sub("email", EMAIL, "[EMAIL]", text)
    text = sub("phone", PHONE, "[PHONE]", text)
    text = sub("student_id", STUDENT_ID, "[ID]", text)
    for name in names or []:
        # every word of the name separately: "Иван Петров" masks "Петров" alone too
        for part in {p for p in re.split(r"\s+", name.strip()) if len(p) >= 3}:
            stem = re.escape(part[:-1]) if len(part) > 4 else re.escape(part)
            # simple Russian inflection: Петров, Петрова, Петрову, Петровым
            pattern = re.compile(rf"(?i)\b{stem}\w{{0,3}}\b")
            text = sub("name", pattern, "[STUDENT]", text)
    text = sub("initials", INITIALS, "[NAME]", text)
    return MaskResult(text=text, counts=counts)


def find_leaks(text: str) -> int:
    """Hard identifiers (e-mail, phone, id) still in the text; 0 means clean.

    Initials are left out: a rubric may cite an author ("по Выготскому Л.С."),
    and the rubric is the teacher's text, not student data."""
    return sum(len(p.findall(text)) for p in (EMAIL, PHONE, STUDENT_ID))
