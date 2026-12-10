"""HW3: baseline and main model on the 8 archive essays, both scored via Groq.

Protocol (docs/ml_system_design_doc.md, section 2.3, stage 2):
- tune: first essay of each task (2 works), used to adjust the prompt.
  Not in the final metric.
- eval: the other 6 works, scored once with the frozen prompts. A rerun needs --force
  and a new --label, so every run stays on disk.

Baseline: legacy-style scoring, one request per criterion, answer 0 or 1
(task-reviewer legacy/Архив/evaluator.py, adapted to 0/1 criteria).
Main model: JSON review with points per criterion (review_model.py, copied from
task-reviewer llm_test). Feedback is in English because the essays are English.

Key: GROQ_API_KEY from the environment or from ./.env in Feedback_Assistant/
(git-ignored).

Usage (from Feedback_Assistant/):
    python3 experiments/hw3/run_groq.py tune --label v2
    python3 experiments/hw3/run_groq.py eval --label v3
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from statistics import mean

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

import review_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # Feedback_Assistant/
DATA = ROOT / "data" / "raw" / "archive"
OUT = ROOT / "experiments" / "hw3" / "out"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
MAIN_ATTEMPTS = (
    5  # retries for invalid JSON (Groq json_validate_failed) or other model errors
)

BASELINE_PROMPT = """Task: {task}

Student Answer: {answer}

Criterion: {criterion}

Evaluate if the student answer meets this criterion. Respond with only the score as an integer (0 or 1), nothing else. There should be ONLY THE SCORE IN INTEGER, NO OTHER TEXT in the response."""  # noqa: E501


def api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("GROQ_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        raise SystemExit(
            "GROQ_API_KEY is not set (environment or Feedback_Assistant/.env)"
        )
    return key


def load(name: str) -> list[dict]:
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def as_list(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


class ModelCallError(Exception):
    """Non-retryable Groq HTTP error; keeps `failed_generation` if Groq sent it."""

    def __init__(self, status: int, text: str, failed_generation: str = "") -> None:
        super().__init__(f"HTTP {status}: {text[:200]}")
        self.failed_generation = failed_generation


# One entry per HTTP call: wall-clock seconds and tokens from the API usage field.
CALLS: list[dict] = []
CALLS_BASELINE_ALL: list[dict] = []
CALLS_MAIN_ALL: list[dict] = []


def _cost(calls: list[dict]) -> dict:
    """Totals over HTTP calls; token counts come from the API usage field."""
    return {
        "calls": len(calls),
        "seconds": round(sum(c["seconds"] for c in calls), 2),
        "prompt_tokens": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": sum(c["completion_tokens"] or 0 for c in calls),
    }


def chat(key: str, messages: list[dict], max_tokens: int, json_mode: bool) -> str:
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_completion_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    started = time.monotonic()
    for attempt in range(30):  # rate limits: back off and retry, do not give up early
        response = httpx.post(GROQ_URL, headers=headers, json=payload, timeout=120)
        if response.status_code not in (429, 503):
            break
        wait = float(response.headers.get("retry-after", 2**attempt))
        print(f"  HTTP {response.status_code}, waiting {wait:.0f}s", flush=True)
        time.sleep(min(wait, 120))
    if response.status_code >= 400:
        try:
            error = response.json().get("error", {})
        except ValueError:
            error = {}
        raise ModelCallError(
            response.status_code, response.text, error.get("failed_generation") or ""
        )
    body = response.json()
    usage = body.get("usage", {})
    CALLS.append(
        {
            "seconds": round(time.monotonic() - started, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
    )
    return body["choices"][0]["message"]["content"] or ""


def baseline_scores(
    key: str, task_text: str, criteria: list, answer: str
) -> tuple[list[int], int]:
    """One request per criterion. Returns scores and how many answers were not 0/1."""
    scores, unparsable = [], 0
    for criterion_text, _max in criteria:
        prompt = BASELINE_PROMPT.format(
            task=task_text, answer=answer, criterion=criterion_text
        )
        content = chat(
            key, [{"role": "user", "content": prompt}], 2048, json_mode=False
        )
        match = re.search(r"[01]", content)
        if match is None:
            unparsable += 1
            scores.append(0)  # legacy default; counted in `unparsable`
        else:
            scores.append(int(match.group(0)))
    return scores, unparsable


def main_scores(key: str, task_text: str, criteria: list, answer: str) -> dict:
    """Points per criterion; None for all criteria if no valid review after retries."""
    criteria_text = "\n".join(
        f"c{i}. {text} (max_points: {max_points})"
        for i, (text, max_points) in enumerate(criteria, start=1)
    )
    user = (
        f"Task:\n{task_text}\n\n"
        f"Criteria (score every one; max_points is fixed, do not change it):\n"
        f"{criteria_text}\n\n"
        f"Student answer:\n{answer}"
    )
    messages = [
        {"role": "system", "content": review_model.SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]

    def points_of(review: review_model.ModelReview) -> list[int | None]:
        by_id = {c.id: c.points for c in review.criteria}
        return [by_id.get(f"c{i}") for i in range(1, len(criteria) + 1)]

    last_error = None
    for attempt in range(1, MAIN_ATTEMPTS + 1):
        try:
            content = chat(key, messages, 8192, json_mode=True)
            review = review_model.parse_model_review(content)
        except ModelCallError as error:
            last_error = str(error)
            # Groq rejects output that is not valid JSON but still returns it as
            # `failed_generation`. The same model output is parsed with our parser;
            # this is recovery of the same answer, not a new prompt.
            if error.failed_generation:
                try:
                    review = review_model.parse_model_review(error.failed_generation)
                except review_model.LLMInvalidResultError:
                    pass
                else:
                    return {
                        "points": points_of(review),
                        "attempts": attempt,
                        "error": None,
                        "salvaged": True,
                    }
        except review_model.LLMInvalidResultError as error:
            last_error = str(error)
        else:
            return {
                "points": points_of(review),
                "attempts": attempt,
                "error": None,
                "salvaged": False,
            }
        print(f"  main attempt {attempt} failed: {last_error[:120]}", flush=True)
    return {
        "points": [None] * len(criteria),
        "attempts": MAIN_ATTEMPTS,
        "error": last_error,
        "salvaged": False,
    }


def _f1(truth: list[int], pred: list[int]) -> float:
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, pred, strict=True))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, pred, strict=True))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, pred, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def metrics(rows: list[dict]) -> dict:
    """rows: {"task_id", "true": [0/1], "pred": [0/1]}.

    Criteria where all true labels are 1
    are reported but left out of macro-F1 (F1 cannot tell the model from 'always 1')."""
    if not rows:
        return {"works": 0}
    mae_sum = mean(abs(sum(r["true"]) - sum(r["pred"])) for r in rows)
    accuracy = mean(
        t == p for r in rows for t, p in zip(r["true"], r["pred"], strict=True)
    )
    f1s, all_ones = [], []
    for i in range(len(rows[0]["true"])):
        truth = [r["true"][i] for r in rows]
        pred = [r["pred"][i] for r in rows]
        if 0 not in truth:
            all_ones.append(i + 1)
        elif 1 in truth:
            f1s.append(_f1(truth, pred))
    return {
        "works": len(rows),
        "mae_sum": round(mae_sum, 3),
        "macro_f1": round(mean(f1s), 3) if f1s else None,
        "criteria_with_both_classes": len(f1s),
        "criteria_all_ones_in_truth": all_ones,
        "criterion_accuracy": round(accuracy, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["tune", "eval"])
    parser.add_argument("--label", required=True, help="run name, e.g. v2 or v3")
    parser.add_argument(
        "--force", action="store_true", help="allow overwriting an existing run"
    )
    args = parser.parse_args()

    key = api_key()
    tasks = {t["id"]: t for t in load("tasks_parsed.jsonl")}
    checks = load("checks_parsed.jsonl")
    seen: set[str] = set()
    tune, held_out = [], []
    for check in checks:  # first essay of each task is for tuning
        (tune if check["task_id"] not in seen else held_out).append(check)
        seen.add(check["task_id"])
    selected = tune if args.mode == "tune" else held_out

    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / f"{args.mode}_{args.label}.json"
    if out_file.exists() and not args.force:
        raise SystemExit(f"{out_file} exists; choose a new --label or pass --force")

    prompt_hash = hashlib.sha256(
        (BASELINE_PROMPT + review_model.SYSTEM_PROMPT).encode("utf-8")
    ).hexdigest()[:12]
    report = {
        "mode": args.mode,
        "label": args.label,
        "model": MODEL,
        "prompts_sha256_12": prompt_hash,
        "main_attempts_max": MAIN_ATTEMPTS,
        "works": [],
    }
    baseline_rows, main_rows = [], []
    for check in selected:
        task = tasks[check["task_id"]]
        criteria = [(text, int(mx)) for text, mx in as_list(task["criteria"])]
        truth = [int(score) for _, score in as_list(check["criteria_results"])]

        calls_before = len(CALLS)
        base, base_unparsable = baseline_scores(
            key, task["task"], criteria, check["answer"]
        )
        baseline_calls = CALLS[calls_before:]
        calls_before = len(CALLS)
        main = main_scores(key, task["task"], criteria, check["answer"])
        main_calls = CALLS[calls_before:]
        CALLS_BASELINE_ALL.extend(baseline_calls)
        CALLS_MAIN_ALL.extend(main_calls)
        points = main["points"]
        main_valid = all(p is not None for p in points)

        baseline_rows.append({"task_id": check["task_id"], "true": truth, "pred": base})
        main_rows.append(
            {
                "task_id": check["task_id"],
                "true": truth,
                "pred": [
                    0 if p is None else p for p in points
                ],  # failures as 0, as in v2
                "valid": main_valid,
            }
        )
        report["works"].append(
            {
                "task_id": check["task_id"],
                "true": truth,
                "baseline": base,
                "baseline_unparsable": base_unparsable,
                "main": points,
                "main_attempts": main["attempts"],
                "main_error": main["error"],
                "main_salvaged": main["salvaged"],
                "cost": {
                    "baseline": _cost(baseline_calls),
                    "main": _cost(main_calls),
                },
            }
        )
        main_text = "FAILED" if not main_valid else str(sum(points))
        print(
            f"{check['task_id']}: true={sum(truth)} baseline={sum(base)} "
            f"main={main_text} attempts={main['attempts']}",
            flush=True,
        )
        # save progress after every work, so a crash or a stop never loses results
        partial = dict(report, complete=False, works_done=len(report["works"]))
        out_file.write_text(
            json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    valid_idx = [i for i, r in enumerate(main_rows) if r["valid"]]
    report["main_failed_works"] = len(main_rows) - len(valid_idx)
    report["baseline_metrics_all"] = metrics(baseline_rows)
    report["main_metrics_all_failures_as_zero"] = metrics(main_rows)
    report["baseline_metrics_valid_works"] = metrics(
        [baseline_rows[i] for i in valid_idx]
    )
    report["main_metrics_valid_works"] = metrics([main_rows[i] for i in valid_idx])
    report["main_salvaged_works"] = sum(w["main_salvaged"] for w in report["works"])
    report["cost_total"] = {
        "baseline": _cost(CALLS_BASELINE_ALL),
        "main": _cost(CALLS_MAIN_ALL),
    }

    report["complete"] = True
    out_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary = {
        key: report[key]
        for key in (
            "main_failed_works",
            "baseline_metrics_all",
            "main_metrics_all_failures_as_zero",
            "baseline_metrics_valid_works",
            "main_metrics_valid_works",
            "main_salvaged_works",
            "cost_total",
        )
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
