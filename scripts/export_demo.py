"""Export what the demo page plays and runs: the year replay, one model per business, and the headline numbers.

Usage: uv run python scripts/export_demo.py   (after scripts/run.py)
"""

from __future__ import annotations

import json
from datetime import date

from run import ROOT, SEED, by_business, replay

from cascade.cascade import outcome
from cascade.data import generate
from cascade.model import Categorizer, features, train
from cascade.normalize import payee

DATA = ROOT / "demo" / "public" / "data"
OUTCOMES = ["rule right", "rule wrong", "model right", "model wrong", "person"]
START = date(2025, 1, 1)


def flatten(node: dict, tree: dict[str, list]) -> int:
    """Add a node and its children to flat arrays: node i splits on feature f[i] at t[i], going to l[i] when
    the value is at most t[i] and to r[i] otherwise. A child below 0 is the leaf v[~child]."""
    if "leaf_value" in node:
        tree["v"].append(float(f"{node['leaf_value']:.7g}"))
        return ~(len(tree["v"]) - 1)
    assert node["decision_type"] == "<=" and node["missing_type"] == "None", "the page only walks <= splits"
    i = len(tree["f"])
    for key in "ftlr":
        tree[key].append(0)
    tree["f"][i], tree["t"][i] = node["split_feature"], node["threshold"]
    tree["l"][i] = flatten(node["left_child"], tree)
    tree["r"][i] = flatten(node["right_child"], tree)
    return i


def compact(model: Categorizer, business: str) -> dict:
    """A trained model as the page loads it: its trees as flat arrays, its words, accounts, map and bar."""
    dumped = model.booster.dump_model()
    trees = []
    for info in dumped["tree_info"]:
        tree: dict[str, list] = {key: [] for key in "ftlrv"}
        flatten(info["tree_structure"], tree)
        trees.append(tree)
    return {
        "business": business,
        "version": model.version,
        "classes": model.classes,
        "vocab": model.vocab,
        "map": model.map.to_dict(),
        "threshold": model.threshold,
        "numClass": dumped["num_class"],
        "trees": trees,
    }


def main() -> None:
    results = json.loads((ROOT / "results" / "results.json").read_text())
    lines = generate(SEED)
    record: list = []
    year = replay(lines, record=record)
    if year["months"] != results["replay"]["months"]:
        raise SystemExit("the replay no longer matches results/results.json: run scripts/run.py first")

    businesses = sorted(by_business(lines))
    events = [
        [
            (line.day - START).days,
            businesses.index(line.business),
            line.text,
            line.amount,
            OUTCOMES.index(outcome(answer, line)),
            answer.account,
            line.account,
        ]
        for _, line, answer in (r for r in record if r[0] == "line")
    ]
    events.sort(key=lambda e: (e[0], e[1]))
    models = sorted([(r[1] - START).days, businesses.index(r[2]), r[3]] for r in record if r[0] == "model")
    rules = sorted(  # by day only: a stable sort keeps "suggested" before "approved" on the same day
        (
            [(day - START).days, businesses.index(business), payee, event, account]
            for business, book in year["books"].items()
            for day, payee, event, account in book.log
        ),
        key=lambda rule: rule[0],
    )

    DATA.mkdir(parents=True, exist_ok=True)
    play = {"start": START.isoformat(), "businesses": businesses, "outcomes": OUTCOMES, "lines": events}
    (DATA / "replay.json").write_text(json.dumps({**play, "models": models, "rules": rules}, separators=(",", ":")))

    numbers = {key: results[key] for key in ("data", "newest", "new_merchants", "per_business_vs_pooled", "latency")}
    numbers["calibration"] = {k: results["calibration"][k] for k in ("ece_raw", "ece_calibrated", "at_chosen_bar")}
    numbers["replay"] = {k: v for k, v in results["replay"].items() if k != "months"}
    numbers["months"] = results["replay"]["months"]
    numbers["months_rules_only"] = results["replay_rules_only"]["months"]
    (DATA / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")

    samples = {}
    for business, own in by_business(lines).items():
        model = train(own)
        (DATA / f"model_{business}.json").write_text(json.dumps(compact(model, business), separators=(",", ":")))
        picked = own[:: max(1, len(own) // 40)]
        probabilities = model.booster.predict(features(picked, model.vocab))
        accounts, confidence = model.answer(picked)
        samples[business] = [
            {
                "text": x.text,
                "amount": x.amount,
                "day": x.day.isoformat(),
                "payee": payee(x.text),
                "p": [round(float(v), 9) for v in p],
                "top": a,
                "confidence": round(float(c), 9),
            }
            for x, p, a, c in zip(picked, probabilities, accounts, confidence, strict=True)
        ]
    (ROOT / "demo" / "tests" / "parity.json").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "demo" / "tests" / "parity.json").write_text(json.dumps(samples, separators=(",", ":")))
    for path in sorted(DATA.glob("*.json")):
        print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
