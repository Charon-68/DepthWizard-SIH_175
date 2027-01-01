import json

import numpy as np
import pytest

from scripts import evaluate_limits
from scripts.evaluate_limits import ErrorCounts
from tests.test_evaluate import model_file
from tests.test_evaluate_scenes import scenes  # noqa: F401


def test_median_le90_and_shares_match_numpy_over_all_pixels():
    counts, errors = ErrorCounts(), []
    for seed in range(3):
        error = np.random.default_rng(seed).normal(1, 4, (50, 60 + seed))
        counts.add(f"DC_{seed}", error, np.zeros_like(error), np.ones(error.shape, bool))
        errors.append(np.abs(error).ravel())
    errors = np.concatenate(errors)
    got = counts.summary()
    assert got["median"] == pytest.approx(np.median(errors), abs=0.02)
    assert got["LE90"] == pytest.approx(np.percentile(errors, 90), abs=0.02)
    for metres in (1, 2, 5):
        assert got[f"within {metres} m"] == pytest.approx((errors <= metres).mean(), abs=0.003)


def test_unknown_pixels_do_not_count_and_huge_errors_do():
    guess = np.array([[0.5, 500, 3, 999]])
    counts = ErrorCounts()
    counts.add("DC_a", guess, np.zeros_like(guess), np.array([[True, True, True, False]]))
    got = counts.summary()
    assert got["pixels"] == 3 and got["within 1 m"] == pytest.approx(1 / 3)
    assert got["within 5 m"] == pytest.approx(2 / 3)


def test_places_are_kept_apart_and_the_range_holds_the_value():
    counts = ErrorCounts()
    for i in range(8):
        flat = np.full((9, 9), float(i % 4))
        counts.add(f"{'urban' if i < 4 else 'forest'}_{i}", flat, flat * 0, flat > -1)
    assert counts.places() == ["forest", "urban"]
    low, high = counts.interval("within 1 m")
    assert low <= counts.summary()["within 1 m"] <= high and low < high
    assert ErrorCounts.from_json(json.loads(json.dumps(counts.to_json()))).summary("urban") \
        == counts.summary("urban")


def test_scenes_compare_the_network_with_the_elevation_model(scenes, tmp_path, capsys):  # noqa: F811
    model = model_file(tmp_path / "flat.safetensors", -9)  # says about 0 m everywhere
    out = tmp_path / "limits.json"
    evaluate_limits.main([model, "--scenes", str(scenes), "--out", str(out), "--device", "cpu"])
    saved = json.loads(out.read_text("utf-8"))
    alone = ErrorCounts.from_json(saved["scenes"]["elevation model alone"])
    assert len(alone.tiles) == 2  # the test scene stays closed
    assert alone.summary()["within 1 m"] == pytest.approx(1 - 40 * 40 / 240**2, abs=0.002)
    assert "LE90" in capsys.readouterr().out


def test_the_test_places_cannot_be_named():
    with pytest.raises(SystemExit):
        evaluate_limits.main(["m.safetensors", "--split", "test"])
