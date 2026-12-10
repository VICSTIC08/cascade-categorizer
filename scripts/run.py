"""Run every experiment and write results/results.json.

Usage: uv run python scripts/run.py
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np

from cascade import calibrate, golden
from cascade.cascade import outcome, suggest
from cascade.data import Line, generate
from cascade.model import Categorizer, promote, train
from cascade.normalize import payee
from cascade.rules import Rule, RuleBook

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "golden" / "v1"
SEED = 2025


def learn_rules(lines: list[Line]) -> RuleBook:
    book = RuleBook()
    for line in lines:
        book.observe(payee(line.text), line.day, line.label)
    return book


def by_business(lines: list[Line]) -> dict[str, list[Line]]:
    groups: dict[str, list[Line]] = defaultdict(list)
    for line in lines:
        groups[line.business].append(line)
    return dict(sorted(groups.items()))


def share(counts: Counter, total: int) -> dict[str, float]:
    keys = ("rule right", "rule wrong", "model right", "model wrong", "person")
    return {k: round(counts[k] / total, 4) for k in keys}


def evaluate(train_lines: list[Line], test_lines: list[Line]) -> tuple[dict, dict[str, Categorizer], list]:
    rules_only, full = Counter(), Counter()
    models, scored = {}, []
    tests = by_business(test_lines)
    for business, own in by_business(train_lines).items():
        test = tests.get(business, [])
        book, model = learn_rules(own), train(own)
        models[business] = model
        if not test:
            continue
        rules_only.update(outcome(a, line) for a, line in zip(suggest(test, book, None), test, strict=True))
        full.update(outcome(a, line) for a, line in zip(suggest(test, book, model), test, strict=True))
        accounts, raw = model.raw(test)
        for account, r, line in zip(accounts, raw, test, strict=True):
            scored.append((float(r), float(model.map(r)), account == line.account, model.threshold))
    n = len(test_lines)
    no_answer = round(sum(line.account is None for line in test_lines) / n, 4)
    result = {
        "cases": n,
        "no_right_answer": no_answer,
        "rules_only": share(rules_only, n),
        "rules_and_model": share(full, n),
    }
    return result, models, scored


def calibration(scored: list) -> dict:
    raw, cal, right, bars = (np.array(col, dtype=float) for col in zip(*scored, strict=True))
    curve = []
    for t in np.arange(0.30, 1.0001, 0.01):
        kept = cal >= t
        if kept.any():
            curve.append([round(float(t), 2), round(float(kept.mean()), 4), round(float(right[kept].mean()), 4)])
    picked = cal >= bars
    bands = []
    for low, high, name in (
        (0, 0.9, "under 90%"),
        (0.9, 0.99, "90 to 99%"),
        (0.99, 0.999, "99 to 99.9%"),
        (0.999, 2, "over 99.9%"),
    ):
        k = (raw >= low) & (raw < high)
        bands.append(
            {
                "band": name,
                "lines": int(k.sum()),
                "says": round(float(raw[k].mean()), 4),
                "mapped": round(float(cal[k].mean()), 4),
                "right": round(float(right[k].mean()), 4),
            }
        )
    return {
        "cases": len(raw),
        "ece_raw": round(calibrate.ece(raw, right), 4),
        "ece_calibrated": round(calibrate.ece(cal, right), 4),
        "brier_raw": round(calibrate.brier(raw, right), 4),
        "brier_calibrated": round(calibrate.brier(cal, right), 4),
        "reliability_raw": [[round(c, 4), round(a, 4), n] for c, a, n in calibrate.reliability(raw, right)],
        "reliability_calibrated": [[round(c, 4), round(a, 4), n] for c, a, n in calibrate.reliability(cal, right)],
        "bands": bands,
        "curve": curve,
        "at_chosen_bar": {
            "coverage": round(float(picked.mean()), 4),
            "precision": round(float(right[picked].mean()), 4),
        },
    }


def pooled_vs_per_business(train_lines: list[Line], test_lines: list[Line], models: dict) -> dict:
    """Top-1 accuracy on lines that have a right answer: one model per business against one for all three."""
    test = [line for line in test_lines if line.account]
    pooled = train(train_lines)
    per = []
    for business, own in by_business(test).items():
        accounts, _ = models[business].raw(own)
        per += [a == line.account for a, line in zip(accounts, own, strict=True)]
    accounts, _ = pooled.raw(test)
    together = [a == line.account for a, line in zip(accounts, test, strict=True)]
    return {
        "cases": len(test),
        "per_business": round(float(np.mean(per)), 4),
        "pooled": round(float(np.mean(together)), 4),
    }


def latency(model: Categorizer, lines: list[Line]) -> dict:
    words = "ALPHA BRAVO CEDAR DELTA ECHO FOXTROT GOLF HOTEL INDIA JULIET".split()
    book = RuleBook()
    for i in range(500):
        name = f"{words[i % 10]} {words[i // 10 % 10]} {words[i // 100]} SUPPLY"
        book.rules[name] = Rule(name, "Materials", "approved")
    feed = [
        f"POS PURCHASE {words[i % 10]} {words[i // 10 % 10]} {words[i // 100 % 5]} SUPPLY #{i}" for i in range(5000)
    ]
    rule_us = []
    for text in feed:
        start = time.perf_counter_ns()
        book.match(payee(text))
        rule_us.append((time.perf_counter_ns() - start) / 1000)
    model_ms = []
    for line in lines[:300]:
        start = time.perf_counter()
        model.answer([line])
        model_ms.append((time.perf_counter() - start) * 1000)

    def pct(xs: list[float], q: int) -> float:
        return round(statistics.quantiles(xs, n=100)[q - 1], 3)

    return {
        "rules": 500,
        "rule_us_p50": pct(rule_us, 50),
        "rule_us_p95": pct(rule_us, 95),
        "model_ms_p50": pct(model_ms, 50),
        "model_ms_p95": pct(model_ms, 95),
    }


def replay(
    lines: list[Line], every: int = 100, start: int = 200, use_model: bool = True, record: list | None = None
) -> dict:
    """Live through the year one day at a time. The system suggests, the bookkeeper decides, the system learns.
    With `record`, every line's answer and every retrain is appended to it, for the demo page to play back."""
    months: list[Counter] = [Counter() for _ in range(12)]
    retrains = promoted = 0
    first_model: date | None = None
    books = {}
    for business, own in by_business(lines).items():
        book, serving, labeled = RuleBook(), None, []
        days: dict[date, list[Line]] = defaultdict(list)
        for line in own:
            days[line.day].append(line)
        for day in sorted(days):
            todays = days[day]
            for answer, line in zip(suggest(todays, book, serving), todays, strict=True):
                months[day.month - 1][outcome(answer, line)] += 1
                if record is not None:
                    record.append(("line", line, answer))
                book.observe(payee(line.text), line.day, line.label)
                labeled.append(line)
                if use_model and len(labeled) >= start and len(labeled) % every == 0:
                    gate = len(labeled) // 5
                    candidate = train(labeled[:-gate])
                    retrains += 1
                    kept = promote(candidate, serving, labeled[-gate:])
                    if record is not None:
                        record.append(("model", day, business, kept))
                    if kept:
                        serving, promoted = candidate, promoted + 1
                        first_model = day if first_model is None else min(first_model, day)
        books[business] = book
    tail = months[10] + months[11]
    return {
        "months": [
            {"month": i + 1, "lines": sum(c.values()), **share(c, sum(c.values()))} for i, c in enumerate(months)
        ],
        "retrains": retrains,
        "promoted": promoted,
        "rejected": retrains - promoted,
        "first_model_day": first_model.isoformat() if first_model else None,
        "nov_dec": share(tail, sum(tail.values())),
        "rules_approved": sum(1 for b in books.values() for _, _, e, _ in b.log if e == "approved"),
        "books": books,
    }


def lifecycle(book: RuleBook, name: str = "QUIKFUEL") -> dict:
    return {
        "business": "cafe",
        "payee": name,
        "decisions": [[d.isoformat(), a] for d, a in book.history[name]],
        "events": [[d.isoformat(), e, a] for d, p, e, a in book.log if p == name],
    }


def environment() -> dict[str, str]:
    """Where these numbers came from: timings depend on the machine, and scores can shift between library versions."""
    return {
        "python": platform.python_version(),
        "lightgbm": lgb.__version__,
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.machine()}",
    }


def main() -> None:
    lines = generate(SEED)
    tests, trains = golden.held_out(lines)
    if GOLDEN.exists():
        if golden.load(GOLDEN) != tests:
            raise SystemExit("the generator no longer makes golden/v1: record a v2 instead of editing v1")
    else:
        golden.record(GOLDEN, tests)
    digest = (GOLDEN / "sha256").read_text().strip()

    newest, models, scored = evaluate(trains["newest"], tests["newest"])
    new_merchants, _, _ = evaluate(trains["new_merchants"], tests["new_merchants"])
    year = replay(lines)
    rules_only = replay(lines, use_model=False)
    results = {
        "data": {"lines": len(lines), "businesses": 3, "seed": SEED, "golden_sha256": digest[:12]},
        "environment": environment(),
        "newest": newest,
        "new_merchants": new_merchants,
        "calibration": calibration(scored),
        "thresholds": {b: round(m.threshold, 4) for b, m in models.items()},
        "leans_on": {b: m.leans_on(5) for b, m in models.items()},
        "per_business_vs_pooled": pooled_vs_per_business(trains["newest"], tests["newest"], models),
        "latency": latency(models["cafe"], tests["newest"]),
        "lifecycle": lifecycle(year.pop("books")["cafe"]),
        "replay": year,
        "replay_rules_only": {"months": rules_only["months"], "nov_dec": rules_only["nov_dec"]},
    }
    out = ROOT / "results" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k not in ("replay", "lifecycle", "calibration")}, indent=2))
    print("calibration", {k: results["calibration"][k] for k in ("ece_raw", "ece_calibrated", "at_chosen_bar")})
    print("replay", {k: v for k, v in year.items() if k != "months"})


if __name__ == "__main__":
    main()
