"""Draw every figure in figures/ from results/results.json.

Usage: uv run python scripts/figures.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"

INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5df", "#fcfcfb"
BLUE, GREEN, ORANGE, LEFT = "#2a78d6", "#1baf7a", "#eb6834", "#d6d4cc"
# The same four outcomes, in the same colours, in every figure.
SEGMENTS = [
    ("Rule, right", BLUE, ("rule right",)),
    ("Model, right", GREEN, ("model right",)),
    ("Wrong", ORANGE, ("rule wrong", "model wrong")),
    ("Left for the bookkeeper", LEFT, ("person",)),
]


def style(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)


def footnote(fig: plt.Figure, text: str) -> None:
    fig.text(0.012, 0.012, text, color=MUTED, fontsize=7.5, ha="left", va="bottom")


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / name, facecolor=SURFACE)
    plt.close(fig)


def stacked(ax: plt.Axes, y: list[float], rows: list[dict], horizontal: bool) -> None:
    """One bar per row, split into the four outcomes, each labelled with its share when there is room."""
    start = [0.0] * len(rows)
    for name, color, keys in SEGMENTS:
        sizes = [sum(row[k] for k in keys) for row in rows]
        draw = ax.barh if horizontal else ax.bar
        draw(y, sizes, 0.62, start, color=color, edgecolor=SURFACE, linewidth=2, label=name)
        for pos, base, size in zip(y, start, sizes, strict=True):
            if size >= (0.06 if horizontal else 0.08):
                xy = (base + size / 2, pos) if horizontal else (pos, base + size / 2)
                ink = INK if color in (LEFT, GREEN) else "white"
                ax.text(*xy, f"{size:.0%}", ha="center", va="center", color=ink, fontsize=8.5)
        start = [s + z for s, z in zip(start, sizes, strict=True)]


def where_answers_come_from(r: dict) -> None:
    rows = [
        r["newest"]["rules_only"],
        r["newest"]["rules_and_model"],
        r["new_merchants"]["rules_only"],
        r["new_merchants"]["rules_and_model"],
    ]
    y = [4.1, 3.3, 1.4, 0.6]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160, facecolor=SURFACE)
    style(ax, grid_axis="x")
    stacked(ax, y, rows, horizontal=True)
    ax.set_yticks(y, ["Rules only", "Rules + model"] * 2, color=INK, fontsize=9.5)
    for top, text in (
        (4.62, f"Newest 20% of the year ({r['newest']['cases']} lines)"),
        (1.92, f"Merchants it never saw ({r['new_merchants']['cases']} lines)"),
    ):
        ax.text(0, top, text, color=MUTED, fontsize=9, ha="left", va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 5.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of held-out bank lines", color=MUTED)
    ax.legend(frameon=False, ncol=4, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, -0.16))
    title(ax, "Who fills in each bank line")
    footnote(
        fig,
        f"3 made-up businesses, {r['data']['lines']:,} lines in 2025 (seed {r['data']['seed']}). "
        f"Golden set {r['data']['golden_sha256']}. {r['newest']['no_right_answer']:.0%} of the newest lines "
        "have no right answer and should be left.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "where_answers_come_from.png")


def a_year_of_bookkeeping(r: dict) -> None:
    replay = r["replay"]
    months = replay["months"]
    x = list(range(1, 13))
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160, facecolor=SURFACE)
    style(ax, grid_axis="y")
    stacked(ax, x, months, horizontal=False)
    ax.set_xticks(x, [date(2025, m, 1).strftime("%b") for m in x], color=MUTED)
    ax.set_ylim(0, 1.13)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylabel("Share of that month's lines", color=MUTED)
    first = date.fromisoformat(replay["first_model_day"])
    ax.text(first.month, 1.015, f"first model\n{first:%b %-d}", color=INK, fontsize=8, ha="center", va="bottom")
    ax.legend(frameon=False, ncol=4, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, -0.1))
    title(ax, "A year of bookkeeping, replayed one day at a time")
    footnote(
        fig,
        f"All 3 businesses. The bookkeeper approves every suggested rule ({replay['rules_approved']} in all). "
        f"The model retrains every 100 new lines: {replay['promoted']} promoted, "
        f"{replay['rejected']} rejected by the gate.",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "a_year_of_bookkeeping.png")


def rule_lifecycle(r: dict) -> None:
    life = r["lifecycle"]
    events = [(date.fromisoformat(d), e, a) for d, e, a in life["events"]]
    ruled = list(dict.fromkeys(a for _, _, a in events))  # accounts a rule ever pointed at, oldest first
    slips = sorted({a for _, a in life["decisions"]} - set(ruled))
    accounts = slips + ruled[::-1]
    row = {a: i for i, a in enumerate(accounts)}
    fig, ax = plt.subplots(figsize=(8.6, 3.8), dpi=160, facecolor=SURFACE)
    style(ax, grid_axis="x")

    approved = [(d, a) for d, e, a in events if e == "approved"]
    ends = [d for d, e, _ in events if e == "needs review"] + [date(2025, 12, 31)]
    for (start, account), end in zip(approved, ends, strict=True):
        ax.barh(row[account], (end - start).days, 0.5, mdates.date2num(start), color=BLUE, alpha=0.16, linewidth=0)
        ax.text(start, row[account] + 0.31, " rule approved", color=BLUE, fontsize=8.5, va="bottom")

    for d, a in life["decisions"]:
        ax.plot(date.fromisoformat(d), row[a], "o", color=INK, markersize=4.5, markeredgecolor=SURFACE)
    for d, e, a in events:
        if e == "needs review":
            ax.plot(d, row[a], "D", color=ORANGE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(
                "2 misses in 30 days:\nneeds review",
                xy=(d, row[a]),
                xytext=(mdates.date2num(d) - 70, row[a] - 0.62),
                color=INK,
                fontsize=8.5,
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 1},
            )

    for d, a in life["decisions"]:
        if a in slips:
            ax.annotate(
                "A bookkeeper slip. One miss\nisn't enough to doubt the rule",
                xy=(date.fromisoformat(d), row[a]),
                xytext=(mdates.date2num(date.fromisoformat(d)) + 25, row[a] - 0.12),
                color=INK,
                fontsize=8.5,
                va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 1},
            )
    ax.set_yticks(range(len(accounts)), accounts, color=INK, fontsize=9.5)
    ax.set_ylim(-0.75, len(accounts) - 0.25)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(date(2024, 12, 25), date(2025, 12, 31))
    title(ax, "One rule's year: the café's fuel card changes use in August")
    footnote(
        fig,
        "Each dot is one QUIKFUEL line and the account the bookkeeper gave it. Shaded: an approved rule is answering.",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "rule_lifecycle.png")


def calibration(r: dict) -> None:
    cal = r["calibration"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.6), dpi=160, facecolor=SURFACE, width_ratios=(1.15, 1))
    for ax in (left, right):
        style(ax, grid_axis="x")
    right.grid(True, axis="y", color=GRID, linewidth=0.8)

    bands = cal["bands"][::-1]
    y = list(range(len(bands)))
    for i, b in zip(y, bands, strict=True):
        left.plot([b["says"], b["right"]], [i, i], color=GRID, linewidth=6, solid_capstyle="round", zorder=1)
    for key, color, marker, name in (
        ("says", ORANGE, "o", f"What the model says (ECE {cal['ece_raw']:.1%})"),
        ("mapped", BLUE, "s", f"After the isotonic map (ECE {cal['ece_calibrated']:.1%})"),
        ("right", INK, "|", "How often it is actually right"),
    ):
        size, edge = (18, INK) if marker == "|" else (8.5, SURFACE)
        left.plot(
            [b[key] for b in bands],
            y,
            marker,
            color=color,
            markersize=size,
            markeredgecolor=edge,
            markeredgewidth=2.5 if marker == "|" else 1,
            label=name,
            zorder=4 if marker == "|" else 3,
        )
    left.set_yticks(y, [f"{b['band']}\n{b['lines']} lines" for b in bands], color=INK, fontsize=9)
    left.set_xlim(0.25, 1.03)
    left.set_ylim(-0.6, len(bands) - 0.4)
    left.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    left.set_xlabel("Confidence and accuracy", color=MUTED)
    left.set_ylabel("Model's raw score", color=MUTED)
    left.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=1)
    title(left, "What a score really means")

    curve = cal["curve"]
    right.plot([c[1] for c in curve], [c[2] for c in curve], color=BLUE, linewidth=2)
    pick = cal["at_chosen_bar"]
    right.plot(pick["coverage"], pick["precision"], "o", color=INK, markersize=8, markeredgecolor=SURFACE, zorder=3)
    right.annotate(
        f"The bars the models picked:\n{pick['coverage']:.0%} answered, {pick['precision']:.1%} right",
        xy=(pick["coverage"], pick["precision"]),
        xytext=(10, 6),
        textcoords="offset points",
        color=INK,
        fontsize=8.5,
    )
    right.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    right.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    right.set_xlabel("Lines the model answers (the rest go to a person)", color=MUTED)
    right.set_ylabel("Answers that are right", color=MUTED)
    title(right, "Higher bar, fewer mistakes")
    footnote(fig, f"The model's top answer on all {cal['cases']} lines of the newest 20%, all three businesses.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "calibration.png")


def main() -> None:
    r = json.loads((ROOT / "results" / "results.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    where_answers_come_from(r)
    a_year_of_bookkeeping(r)
    rule_lifecycle(r)
    calibration(r)


if __name__ == "__main__":
    main()
