"""Rules first, then the model, then a person."""

from __future__ import annotations

from dataclasses import dataclass

from cascade.data import Line
from cascade.model import Categorizer
from cascade.normalize import payee
from cascade.rules import RuleBook


@dataclass(frozen=True)
class Answer:
    account: str | None  # None means "leave it for the bookkeeper"
    confidence: float
    source: str  # "rule", "model" or "person"


def suggest(lines: list[Line], rules: RuleBook, model: Categorizer | None) -> list[Answer]:
    answers: list[Answer | None] = [None] * len(lines)
    rest = []
    for i, line in enumerate(lines):
        account = rules.match(payee(line.text))
        if account:
            answers[i] = Answer(account, 1.0, "rule")  # an approved rule is sure, and costs one dict lookup
        else:
            rest.append(i)
    if model and rest:
        accounts, conf = model.answer([lines[i] for i in rest])
        for i, account, c in zip(rest, accounts, conf, strict=True):
            if c >= model.threshold:
                answers[i] = Answer(account, float(c), "model")
    return [a or Answer(None, 0.0, "person") for a in answers]


def outcome(answer: Answer, line: Line) -> str:
    """'rule right', 'model wrong', 'person' ... scored against the truth, not the bookkeeper's label."""
    if answer.source == "person":
        return "person"
    return f"{answer.source} {'right' if answer.account == line.account else 'wrong'}"
