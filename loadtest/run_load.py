"""Load test of the inference service (HW4).

The service is started separately, e.g. with the mock LLM:
    LLM_BACKEND=mock WORKERS=8 uvicorn feedback_assistant.api:app --port 8000

Scenarios:
- health: GET /health, N concurrent clients, requests per second of the bare API.
- closed: U virtual teachers; each submits a work, polls until the draft is ready,
  then submits the next one. End-to-end latency and throughput per U.
- open: works arrive at a fixed rate (per second) regardless of answers, like a
  deadline peak. Shows where the queue starts to grow and when 503 appears.

Usage:
    python loadtest/run_load.py --scenario closed --levels 1,4,8,16,32 --out out.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import random
import time
from pathlib import Path
from statistics import mean, quantiles

import httpx

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "archive"
POLL_S = 0.25


def payloads() -> list[dict]:
    """Real works from the archive (8 English essays), so request sizes are real."""
    tasks = {}
    for line in (DATA / "tasks_parsed.jsonl").read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        crit = t["criteria"]
        crit = ast.literal_eval(crit) if isinstance(crit, str) else crit
        tasks[t["id"]] = (
            t["task"],
            [{"text": c, "max_points": int(m)} for c, m in crit],
        )
    out = []
    for line in (DATA / "checks_parsed.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        task, criteria = tasks[c["task_id"]]
        out.append(
            {
                "task": task,
                "criteria": criteria,
                "answer": c["answer"],
                "language": "en",
            }
        )
    return out


def pct(values: list[float], q: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 3)
    return round(quantiles(values, n=100, method="inclusive")[q - 1], 3)


class Recorder:
    def __init__(self) -> None:
        self.e2e: list[float] = []
        self.submit: list[float] = []
        self.rejected = 0
        self.failed = 0
        self.errors = 0

    def summary(self, duration: float) -> dict:
        return {
            "completed": len(self.e2e),
            "throughput_per_s": round(len(self.e2e) / duration, 3),
            "e2e_p50_s": pct(self.e2e, 50),
            "e2e_p95_s": pct(self.e2e, 95),
            "e2e_p99_s": pct(self.e2e, 99),
            "e2e_mean_s": round(mean(self.e2e), 3) if self.e2e else None,
            "submit_p50_ms": pct([s * 1000 for s in self.submit], 50),
            "submit_p95_ms": pct([s * 1000 for s in self.submit], 95),
            "rejected_503": self.rejected,
            "failed_reviews": self.failed,
            "http_errors": self.errors,
        }


async def one_review(client: httpx.AsyncClient, body: dict, rec: Recorder) -> None:
    started = time.monotonic()
    try:
        response = await client.post("/v1/reviews", json=body)
    except httpx.HTTPError:
        rec.errors += 1
        return
    rec.submit.append(time.monotonic() - started)
    if response.status_code == 503:
        rec.rejected += 1
        return
    if response.status_code != 202:
        rec.errors += 1
        return
    review_id = response.json()["id"]
    while True:
        await asyncio.sleep(POLL_S)
        try:
            state = (await client.get(f"/v1/reviews/{review_id}")).json()
        except httpx.HTTPError:
            rec.errors += 1
            return
        if state["status"] == "done":
            rec.e2e.append(time.monotonic() - started)
            return
        if state["status"] == "failed":
            rec.failed += 1
            return


async def closed_loop(url: str, users: int, duration: float, works: list[dict]) -> dict:
    rec = Recorder()
    deadline = time.monotonic() + duration
    limits = httpx.Limits(max_connections=users * 2 + 10)
    async with httpx.AsyncClient(base_url=url, timeout=60, limits=limits) as client:

        async def user() -> None:
            while time.monotonic() < deadline:
                rejected_before = rec.rejected
                await one_review(client, random.choice(works), rec)
                if rec.rejected > rejected_before:
                    await asyncio.sleep(1.0)  # back off on 503, as a real client would

        started = time.monotonic()
        await asyncio.gather(*(user() for _ in range(users)))
        elapsed = time.monotonic() - started
    return {"users": users, "duration_s": round(elapsed, 1), **rec.summary(elapsed)}


async def open_loop(url: str, rate: float, duration: float, works: list[dict]) -> dict:
    rec = Recorder()
    limits = httpx.Limits(max_connections=1000)
    async with httpx.AsyncClient(base_url=url, timeout=120, limits=limits) as client:
        started = time.monotonic()
        tasks = []
        sent = 0
        while time.monotonic() - started < duration:
            tasks.append(
                asyncio.create_task(one_review(client, random.choice(works), rec))
            )
            sent += 1
            await asyncio.sleep(random.expovariate(rate))  # Poisson arrivals
        await asyncio.gather(*tasks)  # wait for the queue to drain
        elapsed = time.monotonic() - started
    summary = rec.summary(duration)
    summary["throughput_per_s"] = round(len(rec.e2e) / elapsed, 3)
    return {
        "rate_per_s": rate,
        "sent": sent,
        "drain_s": round(elapsed - duration, 1),
        **summary,
    }


async def health(url: str, concurrency: int, duration: float) -> dict:
    latencies: list[float] = []
    deadline = time.monotonic() + duration
    limits = httpx.Limits(max_connections=concurrency + 10)
    async with httpx.AsyncClient(base_url=url, timeout=10, limits=limits) as client:

        async def worker() -> None:
            while time.monotonic() < deadline:
                t0 = time.monotonic()
                await client.get("/health")
                latencies.append(time.monotonic() - t0)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    ms = [x * 1000 for x in latencies]
    return {
        "concurrency": concurrency,
        "rps": round(len(latencies) / duration, 1),
        "p50_ms": pct(ms, 50),
        "p95_ms": pct(ms, 95),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--scenario", choices=["health", "closed", "open"], required=True
    )
    parser.add_argument("--levels", required=True, help="users, rates or concurrency")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    works = payloads()
    async with httpx.AsyncClient(base_url=args.url) as client:
        service = (await client.get("/metrics")).json()
    results = []
    for raw in args.levels.split(","):
        level = float(raw)
        if args.scenario == "health":
            row = await health(args.url, int(level), args.duration)
        elif args.scenario == "closed":
            row = await closed_loop(args.url, int(level), args.duration, works)
        else:
            row = await open_loop(args.url, level, args.duration, works)
        print(json.dumps(row), flush=True)
        results.append(row)
    async with httpx.AsyncClient(base_url=args.url) as client:
        # Service-side counters (LLM errors, invalid JSON attempts) after the run.
        metrics_after = (await client.get("/metrics")).json()
    report = {
        "scenario": args.scenario,
        "note": args.note,
        "duration_s": args.duration,
        "service": {
            k: service[k] for k in ("backend", "model", "workers", "queue_max")
        },
        "results": results,
        "metrics_after": metrics_after,
    }
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
