import json

import numpy as np
import pytest

from cascade.calibrate import Map, brier, ece, isotonic, pick_threshold, reliability


def test_isotonic_never_goes_down():
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    right = (rng.random(500) < scores**2).astype(float)
    fitted = isotonic(scores, right)
    assert all(a <= b for a, b in zip(fitted.y, fitted.y[1:], strict=False))
    grid = fitted(np.linspace(0, 1, 101))
    assert np.all(np.diff(grid) >= 0)


def test_isotonic_pools_a_violation():
    # Right, wrong, right, right: the first two pool to 0.5.
    fitted = isotonic(np.array([0.1, 0.2, 0.3, 0.4]), np.array([1.0, 0.0, 1.0, 1.0]))
    assert fitted.y == (0.5, 1.0)
    assert fitted.x == pytest.approx((0.15, 0.35))


def test_a_score_below_anything_seen_is_not_sure():
    fitted = isotonic(np.array([0.8, 0.9]), np.array([1.0, 1.0]))
    assert fitted(0.425) == pytest.approx(0.5)
    assert fitted(0.0) == 0.0


def test_ece_is_zero_when_confidence_matches_accuracy():
    conf = np.array([0.75] * 4 + [0.95] * 20)
    right = np.array([1, 1, 1, 0] + [1] * 19 + [0], dtype=float)
    assert ece(conf, right) < 1e-9
    assert abs(ece(np.full(10, 0.9), np.zeros(10)) - 0.9) < 1e-9


def test_pick_threshold_keeps_precision():
    conf = np.array([0.99, 0.98, 0.97, 0.9, 0.8, 0.7])
    right = np.array([1, 1, 1, 1, 0, 0], dtype=float)
    bar = pick_threshold(conf, right, precision=0.95)
    assert bar == 0.9
    assert pick_threshold(conf, np.zeros(6)) > 1


@pytest.mark.parametrize(
    ("scores", "right"),
    [([], []), ([0.5, 0.6], [1.0]), ([0.5, 0.6], [1.0, 0.5]), ([[0.5]], [[1.0]])],
)
def test_isotonic_refuses_inputs_it_cannot_fit(scores, right):
    with pytest.raises(ValueError):
        isotonic(np.array(scores), np.array(right))


def test_isotonic_takes_plain_lists_and_booleans():
    fitted = isotonic([0.2, 0.4, 0.6], [False, True, True])
    assert fitted.y == (0.0, 1.0)


def test_tied_scores_share_one_point():
    fitted = isotonic(np.array([0.5, 0.9, 0.9, 0.9]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert fitted.x == (0.5, 0.9)
    assert fitted(0.9) == pytest.approx(2 / 3)


def test_a_score_of_zero_needs_no_extra_anchor():
    fitted = isotonic(np.array([0.0, 0.0, 0.5]), np.array([0.0, 0.0, 1.0]))
    assert fitted.x == (0.0, 0.5)
    assert fitted(0.0) == 0.0
    assert fitted(0.25) == pytest.approx(0.5)


def test_reliability_bins_match_a_slow_count():
    rng = np.random.default_rng(1)
    conf, right = rng.random(1000), (rng.random(1000) < 0.7).astype(float)
    which = np.minimum((conf * 10).astype(int), 9)
    slow = [(conf[which == b].mean(), right[which == b].mean(), (which == b).sum()) for b in range(10)]
    for (c, a, n), (sc, sa, sn) in zip(reliability(conf, right), slow, strict=True):
        assert (c, a, n) == (pytest.approx(sc), pytest.approx(sa), sn)


def test_no_answers_is_an_error_not_a_zero():
    with pytest.raises(ValueError):
        ece(np.array([]), np.array([]))


@pytest.mark.parametrize("seed", range(5))
def test_pick_threshold_matches_trying_every_bar(seed):
    rng = np.random.default_rng(seed)
    conf = np.round(rng.random(400), 2)  # rounded, so there are plenty of ties
    right = (rng.random(400) < conf).astype(float)
    for precision in (0.8, 0.9, 0.95):
        passing = [t for t in set(conf.tolist()) if right[conf >= t].mean() >= precision]
        slow = max(min(passing), 0.5) if passing else 1.01
        assert pick_threshold(conf, right, precision) == slow


def test_a_map_survives_a_round_trip_through_json():
    rng = np.random.default_rng(2)
    scores = rng.random(300)
    fitted = isotonic(scores, (rng.random(300) < scores).astype(float))
    again = Map.from_dict(json.loads(json.dumps(fitted.to_dict())))
    assert again == fitted


@pytest.mark.parametrize(
    "saved",
    [{"x": [], "y": []}, {"x": [0.2, 0.4], "y": [0.5]}, {"x": [0.4, 0.2], "y": [0.1, 0.5]}, {"x": [0.2], "y": [1.5]}],
)
def test_a_broken_map_is_refused(saved):
    with pytest.raises(ValueError):
        Map.from_dict(saved)


def test_brier_rewards_sure_and_right_answers():
    right = np.array([1.0, 1.0, 0.0, 1.0])
    assert brier(right, right) == 0.0
    assert brier(np.full(4, 0.75), right) == pytest.approx(0.1875)
    assert brier(np.full(4, 0.75), right) < brier(np.full(4, 0.5), right)
    with pytest.raises(ValueError):
        brier(np.array([]), np.array([]))


def test_the_map_lowers_brier_on_overconfident_scores():
    rng = np.random.default_rng(3)
    true = rng.random(2000)
    right = (rng.random(2000) < true).astype(float)
    said = np.sqrt(true)  # always surer than it should be
    fitted = isotonic(said[:1000], right[:1000])
    assert brier(fitted(said[1000:]), right[1000:]) < brier(said[1000:], right[1000:])


def test_one_score_maps_to_a_plain_float_and_an_array_to_an_array():
    fitted = isotonic(np.array([0.2, 0.4, 0.6, 0.8]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert type(fitted(0.5)) is float
    assert type(fitted(np.float64(0.5))) is float
    assert fitted(np.array([0.5, 0.9])).shape == (2,)


def test_settings_that_make_no_sense_are_refused():
    conf, right = np.array([0.6, 0.9]), np.array([1.0, 1.0])
    with pytest.raises(ValueError, match="bin"):
        ece(conf, right, bins=0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        ece(np.array([0.6, 1.2]), right)
    with pytest.raises(ValueError, match="precision"):
        pick_threshold(conf, right, precision=95)
