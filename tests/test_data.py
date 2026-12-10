from cascade.data import generate


def test_every_line_is_in_2025_whatever_the_seed():
    for seed in range(60):
        assert {line.day.year for line in generate(seed)} == {2025}, seed
