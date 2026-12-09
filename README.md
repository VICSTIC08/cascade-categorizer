# cascade-categorizer

[![CI](https://github.com/VICSTIC08/cascade-categorizer/actions/workflows/ci.yml/badge.svg)](https://github.com/VICSTIC08/cascade-categorizer/actions/workflows/ci.yml)

This project picks the account for each line of a small business's bank feed. A rule learned from the
bookkeeper's past choices answers first. If there's no rule, a LightGBM model trained on that business answers,
but only when its calibrated confidence clears a bar. Everything else goes to the bookkeeper. It runs on a year
of synthetic bank lines for three made-up businesses.

## Results

On the newest 20% of the year (399 lines):

| | Right | Wrong | Left for the bookkeeper |
|---|---|---|---|
| Rules only | 73% | 3% | 24% |
| Rules + model | 88% | 3% | 9% |

The model fills in another 14% of lines and adds half a point of mistakes. On merchants it has never seen,
rules can't answer at all, and the model still gets 20% right.

- Calibration cuts the calibration error from 6.4% to 3.2%. At each business's bar, the model answers 69% of
  lines and 98.6% of those are right.
- One model per business beats one shared model, 96.5% to 91.1%.
- Matching a line against 500 rules takes under 2 µs.

![Lines filled in correctly, month by month](figures/year.png)

Replaying 2025 one day at a time, the model starts answering on April 5. By December the system gets 85% of
lines right, against 67% for rules alone.

## How it works

1. **Rules.** Three choices in a row for the same payee, within 60 days, become a rule. Two misses within 30
   days pause it until someone checks.
2. **Model.** One LightGBM model per business, on the amount, the date, which way the money went and the words
   in the payee. A retrained model only replaces the old one if it does at least as well on lines neither has
   seen.
3. **Calibration.** An isotonic map, written from scratch, turns the model's score into how often it's actually
   right. Each business then picks the lowest bar that keeps 95% of answers right.
4. **Golden sets.** The test lines are saved once and locked with a SHA-256 hash, so the numbers can't quietly
   change.

![The model's confidence against how often it's right, before and after the map](figures/calibration.png)

When the model says 97%, it's right 84% of the time. After the map it says 85%.

## Run it

Needs [uv](https://docs.astral.sh/uv/). On a Mac, LightGBM also needs `brew install libomp`.

```
uv sync
uv run pytest -q
uv run python scripts/run.py
uv run python scripts/figures.py
```

## Limits

Synthetic data, one seed and small test sets (399 and 509 lines). In the replay the bookkeeper approves every
rule right away.

## Stack

Python, LightGBM, NumPy, Matplotlib, pytest, GitHub Actions.

MIT licence.
