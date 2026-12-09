# cascade-categorizer

[![CI](https://github.com/VICSTIC08/cascade-categorizer/actions/workflows/ci.yml/badge.svg)](https://github.com/VICSTIC08/cascade-categorizer/actions/workflows/ci.yml)

This project picks the account for each line of a small business's bank feed. A rule learned from the
bookkeeper's own decisions answers first. If no rule matches, a LightGBM model trained on that business's lines
answers, but only when its calibrated confidence clears a bar. Everything else is left for the bookkeeper. It
runs on a year of synthetic bank lines for three made-up businesses.

## Results

On held-out lines. Every number here is in [results/results.json](results/results.json).

- On the newest 20% of the year, rules alone fill in 73% of lines correctly. Adding the model raises that to
  88%, and 3% are wrong.
- On merchants it never saw, rules can't help at all. The model fills in 20% correctly and leaves 76% for a
  person.
- Calibration cuts the model's calibration error from 6.4% to 3.2%. At the bar each business picked, the model
  answers 69% of lines and is right on 98.6% of them.
- One model per business is right 96.5% of the time, against 91.1% for one model shared by all three.
- Matching a line against 500 rules takes 1.8 µs at p95. The model takes 0.06 ms per line.

![Who fills in each bank line, with rules only and with rules plus the model](figures/where_answers_come_from.png)

Note: 7% of the newest lines have no right answer, like cheques and cash withdrawals. Leaving them is correct.

## How it works

```
"POS PURCHASE GREENROOTS NURSERY #4821"
  -> payee "GREENROOTS NURSERY"
  -> approved rule for this payee?     yes -> answer at confidence 1
  -> the business's LightGBM model     -> top account and its raw score
  -> isotonic map                      -> calibrated confidence
  -> over the business's bar?          yes -> answer
                                       no  -> leave it for the bookkeeper
```

- `rules.py` turns three decisions in a row to the same account, within 60 days, into a rule. Two misses
  within 30 days flag it for review and it stops answering.
- `model.py` trains one LightGBM model per business on the amount, the day, the direction of the money and the
  words in the payee. The newest fifth of its lines is held back to fit the confidence map and pick the bar. A
  retrained model only replaces the current one if it does at least as well on lines neither has seen.
- `calibrate.py` fits the map with pool adjacent violators, written from scratch, and measures expected
  calibration error (ECE) over 10 bins.
- `golden.py` saves the test lines once and locks them with a SHA-256 hash. A test fails if one byte changes
  or if the generator stops making the same lines.

The core of the calibration is this loop. It sorts lines by score and merges neighbours until accuracy never
goes down as the score goes up.

```python
for s, r in zip(scores[order], right[order], strict=True):
    blocks.append([float(r), 1.0, float(s)])
    while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
        hits, n, total = blocks.pop()
        blocks[-1][0] += hits
        blocks[-1][1] += n
        blocks[-1][2] += total
```

## A year of bookkeeping

`scripts/run.py` also replays 2025 one day at a time. The system suggests, the bookkeeper decides, and both the
rules and the model learn from it. The model retrains every 100 new lines.

![Share of each month's lines filled in by rules, by the model, wrong, or left](figures/a_year_of_bookkeeping.png)

In January rules handle 35% of lines. The first model starts answering on April 5. By November and December
86% of lines are filled in correctly, 2% are wrong and 12% go to the bookkeeper. The gate turned down 2 of 15
retrained models.

![The café's fuel card rule over the year](figures/rule_lifecycle.png)

Note: On August 1 the café stops delivering and its fuel card becomes the owner's. Two misses flag the old rule
on August 6, and a new rule takes over on August 8.

## Calibration

![Confidence against accuracy, and accuracy against coverage](figures/calibration.png)

LightGBM's raw scores are too sure of themselves. The isotonic map brings them close to how often the model is
actually right.

| Raw score | Lines | Model says | After the map | Right |
|---|---|---|---|---|
| under 90% | 39 | 64% | 55% | 33% |
| 90 to 99% | 57 | 97% | 85% | 84% |
| 99 to 99.9% | 237 | 99.6% | 96.0% | 97.1% |
| over 99.9% | 66 | 99.9% | 100% | 100% |

## Run it

Needs [uv](https://docs.astral.sh/uv/). On a Mac, LightGBM also needs `brew install libomp`.

```bash
git clone https://github.com/VICSTIC08/cascade-categorizer.git
cd cascade-categorizer
uv sync
uv run pytest -q
uv run python scripts/run.py
uv run python scripts/figures.py
```

## Limits

- The data is synthetic, so the numbers show how the parts behave, not how they would do on a real bank feed.
- In the replay the bookkeeper approves every suggested rule right away.
- One seed, and small test sets (399 and 509 lines).
- Timings are from one laptop.

## Stack

Python, LightGBM, NumPy, Matplotlib, pytest, GitHub Actions.

MIT licence.
