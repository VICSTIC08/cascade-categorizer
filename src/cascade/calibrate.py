"""Make a confidence of 0.9 mean "right 9 times in 10"."""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np


@dataclass(frozen=True)
class Map:
    """A never-decreasing curve from the model's raw score to how often it was right."""

    x: tuple[float, ...]
    y: tuple[float, ...]

    @overload
    def __call__(self, raw: float) -> float: ...
    @overload
    def __call__(self, raw: np.ndarray) -> np.ndarray: ...
    def __call__(self, raw: np.ndarray | float) -> np.ndarray | float:
        """One score in, one float out; an array in, an array out."""
        # Anchored at (0, 0) so a score lower than anything seen in validation never reads as sure.
        x, y = ((0.0, *self.x), (0.0, *self.y)) if self.x[0] > 0 else (self.x, self.y)
        mapped = np.interp(raw, x, y)
        return float(mapped) if np.ndim(raw) == 0 else mapped

    def to_dict(self) -> dict[str, list[float]]:
        return {"x": list(self.x), "y": list(self.y)}

    @classmethod
    def from_dict(cls, saved: dict) -> Map:
        """Read a saved map, refusing one that could not have come from isotonic()."""
        x, y = tuple(float(v) for v in saved["x"]), tuple(float(v) for v in saved["y"])
        if not x or len(x) != len(y):
            raise ValueError("a map needs the same number of scores and accuracies, at least one")
        if any(a >= b for a, b in zip(x, x[1:], strict=False)) or any(a >= b for a, b in zip(y, y[1:], strict=False)):
            raise ValueError("a map's scores and accuracies must both go up at every point")
        if not all(0 <= v <= 1 for v in x + y):
            raise ValueError("a map lives between 0 and 1")
        return cls(x, y)


def isotonic(scores: np.ndarray, right: np.ndarray) -> Map:
    """Pool adjacent violators: sort by score, then merge neighbours until accuracy never goes down."""
    scores, right = np.asarray(scores, dtype=float), np.asarray(right, dtype=float)
    if scores.ndim != 1 or scores.shape != right.shape or not len(scores):
        raise ValueError("need one right-or-wrong per score, and at least one score")
    if not np.isin(right, (0.0, 1.0)).all():
        raise ValueError("right must be 0 or 1 for every score")
    # Equal scores start in one block, so the map never has two points at the same score.
    unique, which, counts = np.unique(scores, return_inverse=True, return_counts=True)
    hits = np.bincount(which, weights=right)
    blocks: list[list[float]] = []  # [sum right, count, sum score]
    for s, h, n in zip(unique, hits, counts, strict=True):
        blocks.append([float(h), float(n), float(s) * n])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            hits, n, total = blocks.pop()
            blocks[-1][0] += hits
            blocks[-1][1] += n
            blocks[-1][2] += total
    return Map(tuple(b[2] / b[1] for b in blocks), tuple(b[0] / b[1] for b in blocks))


def reliability(conf: np.ndarray, right: np.ndarray, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean confidence, accuracy, count) for each non-empty bin of equal width, in one pass."""
    conf, right = np.asarray(conf, dtype=float), np.asarray(right, dtype=float)
    if not len(conf):
        raise ValueError("no answers to bin")
    if bins < 1:
        raise ValueError(f"need at least one bin, got {bins}")
    if conf.min() < 0 or conf.max() > 1:
        raise ValueError("confidences must be between 0 and 1")
    which = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(which, minlength=bins)
    total = np.bincount(which, weights=conf, minlength=bins)
    hits = np.bincount(which, weights=right, minlength=bins)
    return [(float(total[b] / n[b]), float(hits[b] / n[b]), int(n[b])) for b in range(bins) if n[b]]


def ece(conf: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the gap between confidence and accuracy, averaged over bins by size."""
    return sum(n * abs(c - a) for c, a, n in reliability(conf, right, bins)) / len(conf)


def brier(conf: np.ndarray, right: np.ndarray) -> float:
    """Mean squared gap between each confidence and what happened (1 right, 0 wrong). Unlike ECE it has no bins,
    and it rewards being sure and right, not only honest."""
    conf, right = np.asarray(conf, dtype=float), np.asarray(right, dtype=float)
    if not len(conf):
        raise ValueError("no answers to score")
    return float(np.mean((conf - right) ** 2))


def pick_threshold(conf: np.ndarray, right: np.ndarray, precision: float = 0.95, floor: float = 0.5) -> float:
    """The lowest bar where the answers at or above it are still right `precision` of the time.
    Above 1 when no bar gets there, so the model answers nothing. One sorted pass, not one scan per score."""
    conf, right = np.asarray(conf, dtype=float), np.asarray(right, dtype=float)
    if not 0 < precision <= 1:
        raise ValueError(f"precision is a share of answers, between 0 and 1, got {precision}")
    order = np.argsort(-conf, kind="stable")
    c, r = conf[order], right[order]
    rate = np.cumsum(r) / np.arange(1, len(c) + 1)  # share right among the answers at or above c[i]
    last = np.append(c[1:] != c[:-1], True)  # a bar at c[i] keeps every tie, so read the last of each run
    passing = c[last & (rate >= precision)]
    return max(float(passing.min()), floor) if len(passing) else 1.01
