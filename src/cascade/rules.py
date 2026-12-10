"""Rules learned from the bookkeeper's own decisions.

A payee put in the same account enough times in a row becomes a suggested rule. Once approved it answers
first, at confidence 1. If the bookkeeper keeps disagreeing with it, it stops answering until someone looks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta


@dataclass
class Rule:
    payee: str
    account: str
    state: str  # suggested -> approved -> needs_review, and retired when a person says so
    misses: list[date] = field(default_factory=list)


@dataclass
class RuleBook:
    agree: int = 3  # decisions in a row to the same account
    window: timedelta = timedelta(days=60)  # ... all inside this window
    max_misses: int = 2  # disagreements with an approved rule ...
    miss_window: timedelta = timedelta(days=30)  # ... inside this window flag it
    auto_approve: bool = True  # stands in for the person who approves suggestions
    rules: dict[str, Rule] = field(default_factory=dict)
    history: dict[str, list[tuple[date, str]]] = field(default_factory=dict)
    log: list[tuple[date, str, str, str]] = field(default_factory=list)  # (day, payee, event, account)

    def match(self, payee: str) -> str | None:
        rule = self.rules.get(payee)
        return rule.account if rule and rule.state == "approved" else None

    def observe(self, payee: str, day: date, account: str) -> None:
        """Record the account a person gave this payee's line."""
        seen = self.history.setdefault(payee, [])
        seen.append((day, account))
        rule = self.rules.get(payee)

        if rule and rule.state == "approved":
            if account != rule.account:
                rule.misses = [d for d in rule.misses if day - d <= self.miss_window] + [day]
                if len(rule.misses) >= self.max_misses:
                    rule.state = "needs_review"
                    self._note(day, payee, "needs review", rule.account)
            return

        recent = [a for d, a in seen if day - d <= self.window][-self.agree :]
        if len(recent) == self.agree and set(recent) == {account}:
            if rule is None or rule.state == "needs_review" or rule.account != account:
                self.rules[payee] = Rule(payee, account, "suggested")
                self._note(day, payee, "suggested", account)
                if self.auto_approve:
                    self.approve(payee, day)

    def approve(self, payee: str, day: date) -> None:
        """Turn a suggested rule on, or turn a flagged one back on after a person has checked it."""
        rule = self._rule(payee)
        if rule.state not in ("suggested", "needs_review"):
            raise ValueError(f"the rule for {payee} is {rule.state}; only a suggested or flagged rule can be approved")
        rule.state, rule.misses = "approved", []
        self._note(day, payee, "approved", rule.account)

    def retire(self, payee: str, day: date) -> None:
        """A person decides a rule is wrong. It stops answering and isn't suggested again for the same account."""
        rule = self._rule(payee)
        rule.state = "retired"
        self._note(day, payee, "retired", rule.account)

    def _rule(self, payee: str) -> Rule:
        if payee not in self.rules:
            raise ValueError(f"no rule for {payee}")
        return self.rules[payee]

    def _note(self, day: date, payee: str, event: str, account: str) -> None:
        self.log.append((day, payee, event, account))
