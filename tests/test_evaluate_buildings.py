import numpy as np
import pytest

from scripts.evaluate_buildings import fit, score, summary


def block(top, left, size=20):
    found = np.zeros((100, 100), bool)
    found[top:top + size, left:left + size] = True
    return found


def test_a_listed_building_is_right_when_half_of_it_is_one():
    truth = block(10, 10) | block(60, 60)
    listed = block(10, 15) | block(60, 10)  # three quarters of the first, and one that is none
    height = np.where(listed, 8.0, 0)
    counts = score(listed, height, np.where(truth, 9.5, 0), truth)
    assert {k: counts[k] for k in ("listed", "right", "true", "found")} == {
        "listed": 2, "right": 1, "true": 2, "found": 1}
    assert counts["errors"] == [pytest.approx(-1.5)]
    total = summary([counts, counts])
    assert total["of these buildings"] == total["of these found"] == 0.5
    assert total["height MAE"] == pytest.approx(1.5) and total["height bias"] == pytest.approx(-1.5)


def test_specks_are_not_true_buildings_and_an_empty_tile_can_be_counted():
    empty = np.zeros((100, 100), bool)
    counts = score(empty, np.zeros(empty.shape), np.zeros(empty.shape), block(10, 10, 5))
    assert counts["listed"] == counts["true"] == 0
    assert summary([counts])["height MAE"] is None


def test_the_rule_learns_what_separates_roofs_from_the_rest():
    rng = np.random.default_rng(0)
    looks = np.stack([rng.normal(size=4000), rng.normal(size=4000), np.ones(4000)])
    roof = rng.random(4000) < 1 / (1 + np.exp(-(2 * looks[0] - 1)))
    assert fit(looks, roof) == pytest.approx([2, 0, -1], abs=0.2)
