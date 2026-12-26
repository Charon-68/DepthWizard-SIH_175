import json

import numpy as np
import pytest

from src.scores import TileScores, compare


def tile(seed, error=0.0, size=40):
    """Heights, classes and a guess whose error is known."""
    rng = np.random.default_rng(seed)
    height = rng.uniform(0, 40, (size, size)).astype(np.float32)
    classes = rng.integers(0, 7, (size, size))
    return height + error, height, np.ones((size, size), bool), classes


def test_metrics_match_numpy_over_all_pixels_of_all_tiles():
    scores, guesses, truths = TileScores(), [], []
    for seed in range(3):
        guess, height, mask, classes = tile(seed, size=20 + 10 * seed)
        guess = guess + np.random.default_rng(seed + 9).normal(1, 3, guess.shape)
        scores.add(f"DC_{seed}_0", guess, height, mask, classes)
        guesses.append(guess.ravel())
        truths.append(height.ravel())
    guess, truth = np.concatenate(guesses), np.concatenate(truths)
    got = scores.summary()["all"]
    assert got["MAE"] == pytest.approx(np.abs(guess - truth).mean(), rel=1e-5)
    assert got["RMSE"] == pytest.approx(np.sqrt(((guess - truth) ** 2).mean()), rel=1e-5)
    assert got["bias"] == pytest.approx((guess - truth).mean(), rel=1e-4)
    assert got["correlation"] == pytest.approx(np.corrcoef(guess, truth)[0, 1], rel=1e-4)


def test_pixels_that_were_not_measured_do_not_count():
    guess, height, mask, classes = tile(0)
    mask[:5] = False
    guess[:5] = 1e6
    scores = TileScores()
    scores.add("DC_0_0", guess, height, mask, classes)
    assert scores.summary()["all"]["RMSE"] == pytest.approx(0, abs=1e-3)


def test_groups_look_at_their_own_pixels_only():
    guess, height, mask, classes = tile(1)
    guess[classes == 3] += 4
    guess[height >= 20] -= 10
    scores = TileScores()
    scores.add("NYC_1", guess, height, mask, classes)
    groups = scores.summary()
    low_building = groups["buildings"]
    assert low_building["RMSE"] > 4
    assert groups["trees"]["bias"] < 0
    assert groups["20 m and taller"]["bias"] < -8
    assert groups["under 3 m"]["bias"] == pytest.approx(
        4 * (classes[height < 3] == 3).mean(), abs=1e-3)


def test_a_group_without_pixels_is_empty_not_perfect():
    guess, height, mask, _ = tile(2)
    scores = TileScores()
    scores.add("PHL_2", guess, height, mask)  # no class map, as for your own reference heights
    assert scores.summary()["buildings"]["RMSE"] is None
    assert scores.summary()["all"]["RMSE"] is not None


def test_cities_can_be_scored_alone():
    scores = TileScores()
    scores.add("DC_1_1", *tile(1, error=2.0))
    scores.add("NYC_7", *tile(2, error=5.0))
    assert scores.summary("DC")["all"]["RMSE"] == pytest.approx(2, rel=1e-3)
    assert scores.summary("NYC")["all"]["RMSE"] == pytest.approx(5, rel=1e-3)
    assert scores.places() == ["DC", "NYC"]


def test_interval_holds_the_estimate_and_shrinks_with_more_tiles():
    widths = []
    for count in (8, 80):
        scores = TileScores()
        for seed in range(count):
            scores.add(f"DC_{seed}_0", *tile(seed, error=2 + seed % 4))
        low, high = scores.interval("RMSE")
        assert low < scores.summary()["all"]["RMSE"] < high
        assert (low, high) == scores.interval("RMSE")  # repeatable
        widths.append(high - low)
    assert widths[1] < widths[0] / 2


def test_comparison_is_paired_so_a_small_steady_gain_is_seen():
    old, new = TileScores(), TileScores()
    for seed in range(30):  # tiles differ a lot, but the new model is always 0.2 m better
        error = 1 + seed % 10
        old.add(f"PHL_{seed}", *tile(seed, error=error))
        new.add(f"PHL_{seed}", *tile(seed, error=error - 0.2))
    result = compare(old, new, "RMSE")
    assert result["difference"] == pytest.approx(-0.2, abs=0.05)
    assert result["low"] < result["difference"] < result["high"] < 0
    assert old.interval("RMSE")[1] - old.interval("RMSE")[0] > 1  # far wider than the gain


def test_comparison_refuses_different_tiles():
    old, new = TileScores(), TileScores()
    old.add("DC_1_1", *tile(1))
    new.add("DC_1_2", *tile(1))
    with pytest.raises(ValueError, match="same tiles"):
        compare(old, new, "RMSE")


def test_scores_survive_a_round_trip_through_a_file(tmp_path):
    scores = TileScores()
    for seed in range(4):
        scores.add(f"DC_{seed}_0", *tile(seed, error=seed))
    path = tmp_path / "scores.json"
    path.write_text(json.dumps(scores.to_json()))
    again = TileScores.from_json(json.loads(path.read_text("utf-8")))
    assert again.summary() == scores.summary()
    assert again.interval("MAE") == scores.interval("MAE")


def test_correlation_within_tiles_does_not_reward_knowing_which_tile_is_high():
    scores = TileScores()
    rng = np.random.default_rng(0)
    for name, level in (("a_1", 0), ("a_2", 1000)):
        truth = level + rng.normal(size=(50, 50))
        scores.add(name, level + rng.normal(size=(50, 50)), truth, np.ones((50, 50), bool))
    assert scores.summary()["all"]["correlation"] > 0.99
    assert abs(scores.within("correlation")) < 0.1
