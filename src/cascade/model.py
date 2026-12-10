"""One LightGBM model per business, trained on its own labeled lines."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np

from cascade.calibrate import Map, isotonic, pick_threshold
from cascade.data import Line
from cascade.normalize import payee

PARAMS = {
    "objective": "multiclass",
    "learning_rate": 0.08,
    "num_leaves": 31,
    "min_data_in_leaf": 5,
    "lambda_l2": 1.0,
    "num_threads": 1,
    "deterministic": True,
    "force_col_wise": True,
    "seed": 7,
    "verbose": -1,
}
ROUNDS = 150
VOCAB = 300
BASE = ["amount", "money in", "day of month", "weekday"]  # the first four feature columns
FEATURES = 1  # bump when features() changes, so an old model can't be mistaken for a new one
MIN_LINES = 50  # below this the newest fifth is too small to fit a confidence map on


def features(lines: list[Line], vocab: list[str]) -> np.ndarray:
    """Amount (log dollars), money in or out, day of month, weekday, then one column per known word."""
    index = {w: i for i, w in enumerate(vocab)}
    x = np.zeros((len(lines), 4 + len(vocab)), dtype=np.float32)
    for row, line in enumerate(lines):
        x[row, :4] = (math.log1p(abs(line.amount) / 100), line.amount > 0, line.day.day, line.day.weekday())
        for word in payee(line.text).split():
            if word in index:
                x[row, 4 + index[word]] = 1
    return x


@dataclass
class Categorizer:
    booster: lgb.Booster
    vocab: list[str]
    classes: list[str]
    map: Map
    threshold: float
    version: str

    def raw(self, lines: list[Line]) -> tuple[list[str], np.ndarray]:
        """The top account for each line and the model's own score for it."""
        return _top(self.booster, self.vocab, self.classes, lines)

    def explain(self, line: Line, top: int = 3) -> list[tuple[str, float]]:
        """The features that moved this line's top account the most, from LightGBM's SHAP values."""
        x = features([line], self.vocab)
        k = int(self.booster.predict(x).argmax(1)[0])
        width = x.shape[1] + 1  # per account: one value per feature, then the bias
        mine = self.booster.predict(x, pred_contrib=True)[0][k * width : (k + 1) * width - 1]
        names = [*BASE, *(f"word {w}" for w in self.vocab)]
        return [(names[i], round(float(mine[i]), 3)) for i in np.argsort(-np.abs(mine))[:top]]

    def ranked(self, line: Line, k: int = 3) -> list[tuple[str, float]]:
        """The k likeliest accounts for one line, best first, each with its calibrated confidence."""
        p = self.booster.predict(features([line], self.vocab))[0]
        return [(self.classes[i], float(self.map(p[i]))) for i in np.argsort(-p, kind="stable")[:k]]

    def leans_on(self, k: int = 5) -> list[tuple[str, float]]:
        """The features this model relies on most across all its trees, as a share of the total split gain."""
        gain = self.booster.feature_importance(importance_type="gain")
        names = [*BASE, *(f"word {w}" for w in self.vocab)]
        return [(names[i], round(float(gain[i] / gain.sum()), 4)) for i in np.argsort(-gain, kind="stable")[:k]]

    def answer(self, lines: list[Line]) -> tuple[list[str], np.ndarray]:
        """The top account and its calibrated confidence."""
        accounts, scores = self.raw(lines)
        return accounts, self.map(scores)

    def save(self, folder: Path) -> None:
        """The trees as LightGBM's own text format, everything else as JSON beside them."""
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "model.txt"))
        meta = {"version": self.version, "vocab": self.vocab, "classes": self.classes, "threshold": self.threshold}
        (folder / "meta.json").write_text(json.dumps({**meta, "map": self.map.to_dict()}, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> Categorizer:
        meta = json.loads((folder / "meta.json").read_text())
        booster = lgb.Booster(model_file=str(folder / "model.txt"))
        if booster.num_feature() != len(BASE) + len(meta["vocab"]):
            raise ValueError(f"{folder}: the model and its word list don't match")
        return cls(
            booster, meta["vocab"], meta["classes"], Map.from_dict(meta["map"]), meta["threshold"], meta["version"]
        )


def _top(booster: lgb.Booster, vocab: list[str], classes: list[str], lines: list[Line]) -> tuple[list[str], np.ndarray]:
    p = booster.predict(features(lines, vocab))
    return [classes[i] for i in p.argmax(1)], p.max(1)


def fit(lines: list[Line]) -> tuple[lgb.Booster, list[str], list[str]]:
    words = Counter(w for line in lines for w in set(payee(line.text).split()))
    vocab = sorted(w for w, n in words.most_common(VOCAB) if n >= 2)
    classes = sorted({line.label for line in lines})
    if len(classes) < 2:
        raise ValueError(f"every line is {classes}: a model needs at least two accounts to choose between")
    y = [classes.index(line.label) for line in lines]
    data = lgb.Dataset(features(lines, vocab), label=y, free_raw_data=False)
    return lgb.train({**PARAMS, "num_class": len(classes)}, data, num_boost_round=ROUNDS), vocab, classes


def train(lines: list[Line]) -> Categorizer:
    """Fit on all but the newest fifth, then fit the confidence map and the threshold on that fifth."""
    if len(lines) < MIN_LINES:
        raise ValueError(f"need at least {MIN_LINES} labeled lines to train, got {len(lines)}")
    lines = sorted(lines, key=lambda line: line.day)
    cut = len(lines) - len(lines) // 5
    booster, vocab, classes = fit(lines[:cut])
    held = lines[cut:]
    accounts, scores = _top(booster, vocab, classes, held)
    right = np.array([a == line.label for a, line in zip(accounts, held, strict=True)], dtype=float)
    fitted = isotonic(scores, right)
    return Categorizer(booster, vocab, classes, fitted, pick_threshold(fitted(scores), right), _version(lines))


def accuracy(model: Categorizer, lines: list[Line]) -> float:
    """Top-1 accuracy against the bookkeeper's labels, the only answers a live system ever sees."""
    if not lines:
        raise ValueError("no lines to score: an empty gate would let any model through")
    accounts, _ = model.raw(lines)
    return float(np.mean([a == line.label for a, line in zip(accounts, lines, strict=True)]))


def promote(candidate: Categorizer, serving: Categorizer | None, gate: list[Line]) -> bool:
    """A new model replaces the serving one only if it does at least as well on lines neither trained on."""
    return serving is None or accuracy(candidate, gate) >= accuracy(serving, gate)


def _version(lines: list[Line]) -> str:
    """Same lines, settings and features, same version: a hash of all three."""
    rows = [(line.day.isoformat(), line.text, line.amount, line.label) for line in lines]
    blob = json.dumps([rows, PARAMS, ROUNDS, VOCAB, FEATURES], sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]
