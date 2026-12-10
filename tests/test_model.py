import random
from dataclasses import replace

import numpy as np
import pytest

from cascade.cascade import suggest
from cascade.data import generate
from cascade.model import MIN_LINES, Categorizer, accuracy, promote, train
from cascade.rules import RuleBook


@pytest.fixture(scope="module")
def physio():
    lines = [line for line in generate() if line.business == "physio"]
    cut = len(lines) - len(lines) // 5
    return lines[:cut], lines[cut:]


def test_the_model_learns_a_business(physio):
    past, future = physio
    model = train(past)
    assert accuracy(model, future) > 0.8
    assert 0.5 <= model.threshold <= 1.01


def test_same_lines_same_version(physio):
    past, _ = physio
    assert train(past).version == train(past).version


def test_the_gate_keeps_the_better_model(physio):
    past, future = physio
    good = train(past)
    rng = random.Random(0)
    shuffled = [replace(line, label=rng.choice([x.label for x in past])) for line in past]
    bad = train(shuffled)
    assert promote(good, None, future)
    assert not promote(bad, good, future)
    assert promote(good, bad, future)


def test_rules_answer_first_and_unsure_lines_go_to_a_person(physio):
    past, future = physio
    book = RuleBook()
    for line in past:
        if "LINENWORKS" in line.text:
            book.observe("LINENWORKS", line.day, "Laundry")
    answers = suggest(future, book, None)
    sources = {a.source for a, line in zip(answers, future, strict=True) if "LINENWORKS" in line.text}
    assert sources == {"rule"}
    assert {a.source for a in answers} == {"rule", "person"}


def test_too_few_lines_or_one_account_is_refused(physio):
    past, _ = physio
    with pytest.raises(ValueError, match="at least"):
        train(past[: MIN_LINES - 1])
    with pytest.raises(ValueError, match="two accounts"):
        train([replace(line, label="Laundry") for line in past[:200]])


def test_an_empty_gate_is_refused(physio):
    past, _ = physio
    model = train(past)
    with pytest.raises(ValueError, match="no lines"):
        promote(model, model, [])


def test_an_answer_names_the_features_behind_it(physio):
    past, future = physio
    model = train(past)
    line = next(line for line in future if "LINENWORKS" in line.text)
    reasons = model.explain(line)
    assert len(reasons) == 3
    assert reasons[0][0] == "word LINENWORKS"
    assert abs(reasons[0][1]) >= abs(reasons[1][1]) >= abs(reasons[2][1])


def test_a_saved_model_answers_exactly_like_the_original(physio, tmp_path):
    past, future = physio
    model = train(past)
    model.save(tmp_path / "physio")
    loaded = Categorizer.load(tmp_path / "physio")
    assert (loaded.version, loaded.threshold, loaded.map) == (model.version, model.threshold, model.map)
    accounts, conf = model.answer(future)
    again, conf_again = loaded.answer(future)
    assert again == accounts
    np.testing.assert_allclose(conf_again, conf, rtol=0, atol=1e-12)


def test_the_runners_up_come_after_the_answer(physio):
    past, future = physio
    model = train(past)
    accounts, confidence = model.answer(future[:30])
    for line, account, c in zip(future[:30], accounts, confidence, strict=True):
        ranked = model.ranked(line)
        assert len(ranked) == 3 and ranked[0] == (account, pytest.approx(c))
        assert ranked[0][1] >= ranked[1][1] >= ranked[2][1]


def test_new_features_mean_a_new_version(physio, monkeypatch):
    past, _ = physio
    before = train(past).version
    monkeypatch.setattr("cascade.model.FEATURES", 2)
    assert train(past).version != before


def test_a_model_says_what_it_leans_on(physio):
    past, _ = physio
    leans = train(past).leans_on(5)
    assert len(leans) == 5
    assert all(a[1] >= b[1] for a, b in zip(leans, leans[1:], strict=False))
    assert 0 < sum(share for _, share in leans) <= 1
    assert "money in" in dict(leans)  # income is the easiest call a bank line offers
