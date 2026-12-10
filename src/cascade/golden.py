"""Golden sets: fixed test lines with the right answer, locked by a SHA-256 hash so they can't drift."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path

from cascade.data import Line


class GoldenSetChanged(Exception):
    pass


def held_out(lines: list[Line]) -> tuple[dict[str, list[Line]], dict[str, list[Line]]]:
    """Two test sets per business, and what each leaves to train on.

    newest: its newest 20% of lines. new_merchants: every line of about a quarter of its merchants,
    picked by hashing the name, so the model has never seen them."""
    tests: dict[str, list[Line]] = {"newest": [], "new_merchants": []}
    for business in sorted({line.business for line in lines}):
        own = [line for line in lines if line.business == business]
        tests["newest"] += own[len(own) - len(own) // 5 :]
        held = {m for m in {line.merchant for line in own} if hashlib.sha256(m.encode()).digest()[0] % 4 == 0}
        tests["new_merchants"] += [line for line in own if line.merchant in held]
    taken = {name: set(test) for name, test in tests.items()}
    return tests, {name: [line for line in lines if line not in taken[name]] for name in tests}


def _digest(folder: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(folder.glob("*.jsonl")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def record(folder: Path, sets: dict[str, list[Line]]) -> str:
    """Write each set as JSON lines and record the folder's hash. A recorded folder is never rewritten."""
    if (folder / "sha256").exists():
        raise FileExistsError(f"{folder} is recorded; make a new version instead")
    folder.mkdir(parents=True)
    for name, lines in sets.items():
        rows = [json.dumps({**asdict(line), "day": line.day.isoformat()}, sort_keys=True) for line in lines]
        (folder / f"{name}.jsonl").write_text("\n".join(rows) + "\n")
    digest = _digest(folder)
    (folder / "sha256").write_text(digest + "\n")
    return digest


def load(folder: Path) -> dict[str, list[Line]]:
    """Read a recorded set, refusing it if any byte changed since it was recorded."""
    if not (folder / "sha256").exists():
        raise GoldenSetChanged(f"{folder} has no recorded hash: record it with golden.record() first")
    if _digest(folder) != (folder / "sha256").read_text().strip():
        raise GoldenSetChanged(f"{folder} no longer matches its recorded hash")
    sets = {}
    for path in sorted(folder.glob("*.jsonl")):
        rows = [json.loads(row) for row in path.read_text().splitlines()]
        sets[path.stem] = [Line(**{**r, "day": date.fromisoformat(r["day"])}) for r in rows]
    return sets
