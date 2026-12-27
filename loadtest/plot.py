"""Charts for the design doc from loadtest/out/*.json -> docs/figures/load_*.svg."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "load"
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "loadtest" / "out"
FIG = ROOT / "docs" / "figures"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1-2
# Main runs: container limited to the pilot VM size (loadtest/run_docker.sh).
PREFIX = "vm2_"
STAND = "контейнер 2 vCPU / 4 ГБ"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def load(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def end_label(ax, x, y, text, color) -> None:
    ax.annotate(
        text,
        (x[-1], y[-1]),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        fontsize=9,
        color=TEXT,
    )
    ax.plot(x[-1], y[-1], "o", color=color, markersize=5)


def open_loop() -> None:
    runs = [
        ("8 воркеров", load(f"{PREFIX}open_w8.json"), BLUE),
        ("16 воркеров", load(f"{PREFIX}open_w16.json"), ORANGE),
    ]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    rates = [r["rate_per_s"] for r in runs[0][1]["results"]]
    left.plot(rates, rates, linestyle=(0, (3, 3)), color=MUTED, linewidth=1)
    left.annotate(
        "= поступает",
        (2.6, 2.6),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=9,
        color=MUTED,
    )
    for label, run, color in runs:
        x = [r["rate_per_s"] for r in run["results"]]
        thr = [r["throughput_per_s"] for r in run["results"]]
        p95 = [r["e2e_p95_s"] for r in run["results"]]
        left.plot(x, thr, color=color, linewidth=2)
        end_label(left, x, thr, label, color)
        right.plot(x, p95, color=color, linewidth=2)
        end_label(right, x, p95, label, color)
    style(
        left,
        "Пропускная способность",
        "Поступает работ в секунду",
        "Готово черновиков в секунду",
    )
    style(right, "Время до черновика, p95", "Поступает работ в секунду", "Секунды")
    right.set_ylim(bottom=0)
    left.set_ylim(bottom=0)
    for ax in (left, right):
        ax.set_xlim(right=max(rates) * 1.25)
    fig.suptitle(
        f"Открытая нагрузка, 30 с на уровень, LLM-заглушка 3.4 с, {STAND}",
        x=0.01,
        ha="left",
        fontsize=9,
        color=MUTED,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(FIG / "load_open.svg", metadata={"Date": None})


def closed_loop() -> None:
    run = load(f"{PREFIX}closed_w8.json")["results"]
    users = [r["users"] for r in run]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    p50 = [r["e2e_p50_s"] for r in run]
    p95 = [r["e2e_p95_s"] for r in run]
    left.plot(users, p50, color=BLUE, linewidth=2)
    end_label(left, users, p50, "p50", BLUE)
    left.plot(users, p95, color=ORANGE, linewidth=2)
    end_label(left, users, p95, "p95", ORANGE)
    thr = [r["throughput_per_s"] for r in run]
    right.plot(users, thr, color=BLUE, linewidth=2)
    end_label(right, users, thr, f"{thr[-1]:.2f}/с", BLUE)
    style(left, "Время до черновика", "Одновременных преподавателей", "Секунды")
    style(
        right,
        "Пропускная способность",
        "Одновременных преподавателей",
        "Черновиков в секунду",
    )
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.set_xticks(users, [str(u) for u in users])
        ax.set_ylim(bottom=0)
        ax.set_xlim(right=users[-1] * 1.6)
    fig.suptitle(
        f"Закрытая нагрузка, 8 воркеров, LLM-заглушка 3.4 с, {STAND}",
        x=0.01,
        ha="left",
        fontsize=9,
        color=MUTED,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(FIG / "load_closed.svg", metadata={"Date": None})


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    open_loop()
    closed_loop()
    print("saved", FIG / "load_open.svg", FIG / "load_closed.svg")
