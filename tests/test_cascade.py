from dataclasses import replace

import pytest

from cascade.cascade import Answer, outcome, suggest
from cascade.data import generate
from cascade.model import train
from cascade.rules import RuleBook


@pytest.fixture(scope="module")
def physio():
    lines = [line for line in generate() if line.business == "physio"]
    cut = len(lines) - len(lines) // 5
    return train(lines[:cut]), lines[cut:]


def test_an_approved_rule_beats_a_sure_model(physio):
    model, future = physio
    linen = [line for line in future if "LINENWORKS" in line.text]
    book = RuleBook()
    for day in (1, 2, 3):
        book.observe("LINENWORKS", future[0].day.replace(day=day), "Training")
    assert {a.account for a in suggest(linen, RuleBook(), model)} == {"Laundry"}
    assert {(a.source, a.account) for a in suggest(linen, book, model)} == {("rule", "Training")}


def test_a_model_under_its_bar_leaves_the_line_for_a_person(physio):
    model, future = physio
    never = replace(model, threshold=1.01)
    assert {a.source for a in suggest(future, RuleBook(), never)} == {"person"}


def test_outcomes_are_scored_against_the_truth_not_the_label():
    line = generate()[0]
    slipped = replace(line, label="Meals")
    assert outcome(Answer(line.account, 0.9, "model"), slipped) == "model right"
    assert outcome(Answer("Meals", 0.9, "model"), slipped) == "model wrong"
    assert outcome(Answer(None, 0.0, "person"), slipped) == "person"
