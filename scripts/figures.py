"""Draw the figures in figures/ from results/results.json.

Usage: uv run python scripts/figures.py
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#ececea"
BLUE, ORANGE = "#257de0", "#f47230"


def style(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def year(r: dict) -> None:
    """Share of each month's lines filled in correctly, with and without the model."""
    full = [m["rule right"] + m["model right"] for m in r["replay"]["months"]]
    rules = [m["rule right"] for m in r["replay_rules_only"]["months"]]
    x = list(range(1, 13))
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    style(ax)

    ax.fill_between(x, rules, full, color=BLUE, alpha=0.08, linewidth=0)
    july = 6  # label the shaded gap where it is wide
    gap = (rules[july] + full[july]) / 2
    ax.text(x[july], gap, "what the model adds", color=BLUE, fontsize=9, ha="center", va="center")
    for values, color, marker, name in ((full, BLUE, "o", "rules + model"), (rules, ORANGE, "s", "rules only")):
        ax.plot(x, values, color=color, marker=marker, linewidth=2.2, markersize=5.5, markeredgecolor="white")
        ax.text(12.25, values[-1], f"{name}  {values[-1]:.0%}", color=color, fontsize=9.5, va="center")

    first = date.fromisoformat(r["replay"]["first_model_day"])
    at = first.month + (first.day - 1) / 31
    ax.axvline(at, color=MUTED, linewidth=1, linestyle=":")
    ax.text(at + 0.12, 0.34, f"first model\n{first:%b %-d}".lower(), color=MUTED, fontsize=8.5)

    ax.set_xticks(x, [date(2025, m, 1).strftime("%b").lower() for m in x])
    ax.set_xlim(0.7, 12.3)
    ax.set_ylim(0.3, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Lines filled in correctly, month by month", loc="left", color=INK, fontsize=12, pad=10)
    fig.text(
        0.01,
        0.01,
        f"{r['data']['lines']:,} lines from 3 made-up businesses, replayed one day at a time.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 0.88, 1))
    fig.savefig(FIGURES / "year.png")
    plt.close(fig)


def calibration(r: dict) -> None:
    """Confidence against accuracy for four bands of raw score, before and after the map."""
    cal = r["calibration"]
    fig, ax = plt.subplots(figsize=(6.6, 5.0), dpi=200)
    style(ax)

    ax.plot([0.3, 1.0], [0.3, 1.0], "--", color=MUTED, linewidth=1)
    ax.text(0.47, 0.5, "honest", color=MUTED, fontsize=9, rotation=45, ha="center")
    for b in cal["bands"]:
        ax.annotate(
            "",
            xy=(b["mapped"], b["right"]),
            xytext=(b["says"], b["right"]),
            arrowprops={"arrowstyle": "->", "color": "#b9b8b2", "linewidth": 1.2, "shrinkA": 5, "shrinkB": 6},
        )
        lift = 0.035 if b["right"] >= 0.995 else 0  # keep the top band's label off the one below it
        ax.text(
            b["mapped"] - 0.025,
            b["right"] + lift,
            f"score {b['band']}, {b['lines']} lines",
            color=MUTED,
            fontsize=8,
            ha="right",
            va="center",
        )
    for key, color, marker, name in (
        ("says", ORANGE, "o", f"what the model says: ECE {cal['ece_raw']:.1%}, Brier {cal['brier_raw']:.3f}"),
        ("mapped", BLUE, "s", f"after the map: ECE {cal['ece_calibrated']:.1%}, Brier {cal['brier_calibrated']:.3f}"),
    ):
        ax.plot(
            [b[key] for b in cal["bands"]],
            [b["right"] for b in cal["bands"]],
            marker,
            color=color,
            markersize=8.5,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=name,
        )

    ax.set_xlim(0.25, 1.03)
    ax.set_ylim(0.25, 1.07)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Confidence", color=MUTED, fontsize=9.5)
    ax.set_ylabel("How often it's right", color=MUTED, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax.set_title("Below the line = too sure", loc="left", color=INK, fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "calibration.png")
    plt.close(fig)


def main() -> None:
    r = json.loads((ROOT / "results" / "results.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next(
        (f for f in ("Inter", "Helvetica Neue", "Arial") if f in installed), "DejaVu Sans"
    )
    year(r)
    calibration(r)


if __name__ == "__main__":
    main()
