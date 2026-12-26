import json

import numpy as np
import pytest
import torch

from scripts import evaluate
from src.height_model import HeightModel
from src.networks import build


@pytest.fixture
def tiles(make_tile):
    """Training says buildings are 10 m, the city to score has 14 m ones. Two cities."""
    for split, metres in (("train", 10), ("test", 14)):
        for city in ("DC_00_0", "PHL_"):
            for n in range(3):
                height = np.zeros((64, 64), np.float32)
                height[16:40, 16:40] = metres
                classes = np.where(height > 0, 3, 1).astype(np.float32)
                height[56:] = -5  # not measured
                root = make_tile(f"{city}{n}", split=split, height=height, cls=classes)
    return root


def model_file(path, bias):
    network = build("unet", width=8)
    torch.nn.init.zeros_(network.head.weight)
    torch.nn.init.constant_(network.head.bias, bias)
    HeightModel(network, 0.25, "unet", {"width": 8}).save(path)
    return str(path)


def run(tiles, tmp_path, *models, more=()):
    out = tmp_path / "scores.json"
    evaluate.main(["--data", str(tiles), "--split", "test", "--out", str(out), "--device", "cpu",
                   *models, *more])
    return json.loads(out.read_text("utf-8"))


def test_models_are_scored_next_to_two_simple_guesses(tiles, tmp_path, capsys):
    low = model_file(tmp_path / "low.safetensors", -9)
    high = model_file(tmp_path / "high.safetensors", 1)
    saved = run(tiles, tmp_path, low, high)
    assert list(saved["scores"]) == ["0 m everywhere", "same height everywhere",
                                     "average of the true class", "the same, per city",
                                     "low", "high"]
    flat = evaluate.TileScores.from_json(saved["scores"]["0 m everywhere"])
    assert flat.summary()["buildings"]["MAE"] == pytest.approx(14)
    by_class = evaluate.TileScores.from_json(saved["scores"]["average of the true class"])
    assert by_class.summary()["buildings"]["RMSE"] == pytest.approx(4)
    assert by_class.summary()["ground and road"]["RMSE"] == pytest.approx(0)
    said = capsys.readouterr().out
    assert "6 tiles" in said and "PHL" in said and "20 m and taller" in said
    assert "high against low" in said  # the last model is compared with the one before it


def test_scores_that_were_already_made_are_not_made_again(tiles, tmp_path):
    """The final test is looked at once. A second look has to be asked for by deleting a file."""
    low = model_file(tmp_path / "low.safetensors", -9)
    run(tiles, tmp_path, low)
    with pytest.raises(SystemExit, match="already"):
        run(tiles, tmp_path, low)


def test_saved_scores_can_be_shown_again_without_the_tiles(tiles, tmp_path, capsys):
    saved = tmp_path / "scores.json"
    run(tiles, tmp_path, model_file(tmp_path / "low.safetensors", -9))
    first = capsys.readouterr().out
    evaluate.main(["--show", str(saved)])
    assert capsys.readouterr().out in first


def test_models_can_be_scored_on_coarser_copies_of_the_photos(tiles, tmp_path, capsys):
    """The final photos of the hackathon have 0.6 m pixels, and others up to 10 m."""
    low = model_file(tmp_path / "low.safetensors", -9)
    saved = run(tiles, tmp_path, low, more=("--also-at", "0.6", "2"))
    assert list(saved["coarser"]) == ["0.6", "2.0"]
    same = [evaluate.TileScores.from_json(s["low"]).summary()["all"]["RMSE"]
            for s in (saved["scores"], *saved["coarser"].values())]
    assert same == pytest.approx([same[0]] * 3, abs=0.01)  # this model says the same everywhere
    assert "2.0 m per pixel" in capsys.readouterr().out


def test_missing_tiles_are_explained(tmp_path):
    with pytest.raises((SystemExit, FileNotFoundError), match="download"):
        run(tmp_path / "nothing", tmp_path, model_file(tmp_path / "low.safetensors", -9))


def test_pixels_without_a_class_do_not_count_in_the_class_averages(tiles, make_tile):
    before = evaluate.training_averages(tiles)[1][None]
    classes = np.full((64, 64), 255, np.uint8)  # as in NYC_30653
    make_tile("NYC_30653", split="train", size=64, cls=classes,
              height=np.full((64, 64), 90, np.float32))
    after = evaluate.training_averages(tiles)[1][None]
    assert torch.equal(after[[1, 3]], before[[1, 3]])  # ground and buildings, the classes here


def test_tiles_without_classes_can_be_scored(tiles, make_tile, tmp_path):
    """The Swiss tiles have heights but no classes. The class average falls back to the overall."""
    make_tile("CH_town", split="test", cls=np.full((64, 64), 255, np.uint8),
              height=np.full((64, 64), 5, np.float32))
    saved = run(tiles, tmp_path, model_file(tmp_path / "a.safetensors", 0))
    assert "CH_town" in saved["scores"]["average of the true class"]["tiles"]
