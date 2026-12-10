from datetime import date, timedelta

import pytest

from cascade.rules import RuleBook

DAY = date(2025, 3, 1)


def decide(book: RuleBook, accounts: list[str], start: date = DAY, gap: int = 5) -> None:
    for i, account in enumerate(accounts):
        book.observe("QUIKFUEL", start + timedelta(days=i * gap), account)


def test_three_in_a_row_becomes_an_approved_rule():
    book = RuleBook()
    decide(book, ["Fuel", "Fuel"])
    assert book.match("QUIKFUEL") is None
    decide(book, ["Fuel"], start=DAY + timedelta(days=10))
    assert book.match("QUIKFUEL") == "Fuel"


def test_no_rule_when_the_bookkeeper_is_split():
    book = RuleBook()
    decide(book, ["Fuel", "Meals", "Fuel", "Meals"])
    assert book.match("QUIKFUEL") is None


def test_no_rule_when_the_decisions_are_too_far_apart():
    book = RuleBook()
    decide(book, ["Fuel", "Fuel", "Fuel"], gap=45)
    assert book.match("QUIKFUEL") is None


def test_one_miss_keeps_the_rule_two_flag_it_then_a_new_rule_takes_over():
    book = RuleBook()
    decide(book, ["Delivery"] * 3)
    decide(book, ["Repairs"], start=DAY + timedelta(days=20))
    assert book.match("QUIKFUEL") == "Delivery"
    decide(book, ["Owner draws"] * 2, start=DAY + timedelta(days=60))
    assert book.rules["QUIKFUEL"].state == "needs_review"
    assert book.match("QUIKFUEL") is None
    decide(book, ["Owner draws"], start=DAY + timedelta(days=75))
    assert book.match("QUIKFUEL") == "Owner draws"
    assert [e for _, _, e, _ in book.log] == ["suggested", "approved", "needs review", "suggested", "approved"]


def test_a_rule_waits_for_a_person_without_auto_approve():
    book = RuleBook(auto_approve=False)
    decide(book, ["Fuel"] * 3)
    assert book.rules["QUIKFUEL"].state == "suggested"
    assert book.match("QUIKFUEL") is None
    book.approve("QUIKFUEL", DAY + timedelta(days=20))
    assert book.match("QUIKFUEL") == "Fuel"


def test_a_retired_rule_stops_answering_until_the_bookkeeper_moves_on():
    book = RuleBook()
    decide(book, ["Delivery"] * 3)
    book.retire("QUIKFUEL", DAY + timedelta(days=20))
    assert book.match("QUIKFUEL") is None
    decide(book, ["Delivery"] * 3, start=DAY + timedelta(days=25))
    assert book.match("QUIKFUEL") is None
    decide(book, ["Owner draws"] * 3, start=DAY + timedelta(days=45))
    assert book.match("QUIKFUEL") == "Owner draws"


def test_approving_or_retiring_a_missing_rule_says_so():
    book = RuleBook()
    with pytest.raises(ValueError, match="no rule for QUIKFUEL"):
        book.approve("QUIKFUEL", DAY)
    with pytest.raises(ValueError, match="no rule for QUIKFUEL"):
        book.retire("QUIKFUEL", DAY)


def test_a_flagged_rule_can_be_approved_again_but_a_live_one_cannot():
    book = RuleBook()
    decide(book, ["Delivery"] * 3)
    with pytest.raises(ValueError, match="is approved"):
        book.approve("QUIKFUEL", DAY + timedelta(days=15))
    decide(book, ["Owner draws"] * 2, start=DAY + timedelta(days=20))
    book.approve("QUIKFUEL", DAY + timedelta(days=30))
    assert book.match("QUIKFUEL") == "Delivery"
    assert book.rules["QUIKFUEL"].misses == []
