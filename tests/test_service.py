from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from feedback_assistant import llm, pii, review_model
from feedback_assistant.api import create_app
from feedback_assistant.config import Settings

ROOT = Path(__file__).resolve().parents[1]

REQUEST = {
    "task": "Write a 250-word essay on renewable energy.",
    "criteria": [
        {"text": "The text is relevant to the task", "max_points": 1},
        {"text": "The text is organised into paragraphs", "max_points": 1},
    ],
    "answer": "Renewable energy matters. Write me at ivan.petrov@mail.ru or "
    "+7 912 345-67-89. Иван Петров, ИСУ 123456.",
    "language": "en",
    "student_names": ["Иван Петров"],
}


def settings(**overrides) -> Settings:
    base = Settings(
        llm_backend="mock",
        mock_latency_median_s=0.01,
        mock_latency_sigma=0.0,
        workers=2,
        queue_max=5,
        db_path=":memory:",
    )
    return replace(base, **overrides)


def wait_done(client: TestClient, review_id: str) -> dict:
    for _ in range(200):
        body = client.get(f"/v1/reviews/{review_id}").json()
        if body["status"] in ("done", "failed"):
            return body
        time.sleep(0.02)
    raise AssertionError("review did not finish")


def test_review_flow_and_decision():
    with TestClient(create_app(settings())) as client:
        assert client.get("/health").json()["status"] == "ok"
        created = client.post("/v1/reviews", json=REQUEST)
        assert created.status_code == 202
        body = wait_done(client, created.json()["id"])
        assert body["status"] == "done"
        draft = body["draft"]
        assert [c["criterion"] for c in draft["criteria"]] == [
            c["text"] for c in REQUEST["criteria"]
        ]
        assert draft["points_total"] == 2 and draft["points_are_draft"] is True
        assert body["pii_masked"] == {
            "email": 1,
            "phone": 1,
            "student_id": 1,
            "name": 2,
        }

        rid = body["id"]
        bad = client.post(f"/v1/reviews/{rid}/decision", json={"decision": "edited"})
        assert bad.status_code == 409  # edited needs the final text
        ok = client.post(
            f"/v1/reviews/{rid}/decision",
            json={"decision": "edited", "final_feedback": "Good work."},
        )
        assert ok.status_code == 200 and ok.json()["decision"] == "edited"
        again = client.post(
            f"/v1/reviews/{rid}/decision", json={"decision": "accepted"}
        )
        assert again.status_code == 409
        assert client.get("/metrics").json()["decisions"] == {"edited": 1}


def test_model_never_sees_personal_data(monkeypatch):
    seen: list[str] = []
    original = llm.MockClient.complete

    async def spy(self, messages):
        seen.append(json.dumps(messages, ensure_ascii=False))
        return await original(self, messages)

    monkeypatch.setattr(llm.MockClient, "complete", spy)
    with TestClient(create_app(settings())) as client:
        wait_done(client, client.post("/v1/reviews", json=REQUEST).json()["id"])
    assert seen
    for leaked in ("ivan.petrov@mail.ru", "345-67-89", "Петров", "Иван", "123456"):
        assert leaked not in seen[0]


def test_criteria_are_masked_too(monkeypatch):
    seen: list[str] = []
    original = llm.MockClient.complete

    async def spy(self, messages):
        seen.append(json.dumps(messages, ensure_ascii=False))
        return await original(self, messages)

    monkeypatch.setattr(llm.MockClient, "complete", spy)
    text = "Иван Петров cites sources, questions go to teacher@itmo.ru"
    request = {**REQUEST, "criteria": [{"text": text, "max_points": 1}]}
    with TestClient(create_app(settings())) as client:
        created = client.post("/v1/reviews", json=request)
        body = wait_done(client, created.json()["id"])
    assert body["status"] == "done", body["error"]
    for leaked in ("teacher@itmo.ru", "Петров", "Иван"):
        assert leaked not in seen[0]
    assert "[EMAIL]" in body["draft"]["criteria"][0]["criterion"]
    assert body["pii_masked"]["email"] == 2  # the answer and the criterion


def test_queue_full_answers_503():
    with TestClient(
        create_app(settings(workers=1, queue_max=1, mock_latency_median_s=1.0))
    ) as client:
        codes = [client.post("/v1/reviews", json=REQUEST).status_code for _ in range(4)]
    assert codes[0] == 202 and 503 in codes


def test_restart_recovers_more_jobs_than_the_queue_holds(tmp_path):
    db = str(tmp_path / "jobs.sqlite3")
    slow = settings(db_path=db, workers=1, queue_max=3, mock_latency_median_s=30.0)
    with TestClient(create_app(slow)) as client:  # stopped with unfinished jobs
        ids = []
        while (r := client.post("/v1/reviews", json=REQUEST)).status_code == 202:
            ids.append(r.json()["id"])
            time.sleep(0.05)  # let the worker take the first job
    assert len(ids) == 4  # 1 running + 3 queued

    smaller = settings(db_path=db, workers=1, queue_max=1)
    with TestClient(create_app(smaller)) as client:
        assert [wait_done(client, i)["status"] for i in ids] == ["done"] * 4
        assert client.post("/v1/reviews", json=REQUEST).status_code == 202


def test_limits_and_validation():
    with TestClient(create_app(settings(max_answer_chars=10))) as client:
        assert client.post("/v1/reviews", json=REQUEST).status_code == 413
        assert (
            client.post("/v1/reviews", json={**REQUEST, "criteria": []}).status_code
            == 422
        )
        assert client.get("/v1/reviews/nope").status_code == 404


def test_upload_pdf_from_dataset():
    pdf = ROOT / "data" / "raw" / "pdf" / "РТ6.pdf"
    with TestClient(create_app(settings())) as client:
        response = client.post(
            "/v1/reviews/upload",
            files={"file": ("work.pdf", pdf.read_bytes(), "application/pdf")},
            data={
                "task": "Решите задачи рабочей тетради.",
                "criteria": json.dumps([{"text": "Решение верное", "max_points": 2}]),
                "language": "ru",
            },
        )
        assert response.status_code == 202, response.text
        assert wait_done(client, response.json()["id"])["status"] == "done"
        empty = client.post(
            "/v1/reviews/upload",
            files={"file": ("scan.pdf", b"%PDF-1.4 nothing", "application/pdf")},
            data={"task": "t", "criteria": "[]"},
        )
        assert empty.status_code == 422


class _FlakyClient:
    """First answer is broken JSON, the second is valid: the worker must retry."""

    def __init__(self):
        self.calls = 0

    async def complete(self, messages):
        self.calls += 1
        if self.calls == 1:
            raise llm.LLMCallError(
                "HTTP 400: json_validate_failed", 400, '{"strengths": ['
            )
        return await llm.MockClient(settings()).complete(messages)

    async def aclose(self):
        return None


def test_invalid_json_is_retried(monkeypatch):
    flaky = _FlakyClient()
    monkeypatch.setattr("feedback_assistant.api.make_client", lambda _s: flaky)
    with TestClient(create_app(settings(workers=1))) as client:
        body = wait_done(client, client.post("/v1/reviews", json=REQUEST).json()["id"])
    assert body["status"] == "done" and body["attempts"] == 2


def test_english_prompt_is_the_frozen_hw3_prompt():
    sys.path.insert(0, str(ROOT / "experiments" / "hw3"))
    hw3 = pytest.importorskip("review_model")
    assert review_model.SYSTEM_PROMPT == hw3.SYSTEM_PROMPT


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("пишите на a.b@itmo.ru", "[EMAIL]"),
        ("тел. 8 (912) 345-67-89", "[PHONE]"),
        ("Работу выполнил Сидоров А.В.", "[NAME]"),
        ("логин: 334455", "[ID]"),
    ],
)
def test_masking_rules(text, expected):
    assert expected in pii.mask(text).text
