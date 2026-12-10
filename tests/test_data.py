from cascade.data import BUSINESSES, chart, generate


def test_every_line_is_in_2025_whatever_the_seed():
    for seed in range(60):
        assert {line.day.year for line in generate(seed)} == {2025}, seed


def test_every_answer_and_label_is_in_the_business_chart():
    for line in generate():
        accounts = chart(line.business)
        assert line.label in accounts, line
        assert line.account is None or line.account in accounts, line


def test_each_business_has_its_own_chart():
    assert len({tuple(chart(b)) for b in BUSINESSES}) == len(BUSINESSES)
