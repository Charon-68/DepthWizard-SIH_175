import json

import numpy as np
import pytest
import torch

from scripts import make_figures
from src.height_model import HeightModel
from src.networks import build
from src.scores import TileScores


@pytest.fixture
def tiles(make_tile):
    for city in ("DC_00_0", "NYC_", "PHL_"):
        for n in range(3):
            height = np.zeros((64, 64), np.float32)
            height[16:40, 16:40] = 10
            root = make_tile(f"{city}{n}", split="test", height=height)
    return root


def scores_with_errors(errors: dict[str, float]) -> TileScores:
    scores = TileScores()
    for tile, error in errors.items():
        truth = torch.zeros(4, 4)
        scores.add(tile, truth + error, truth, torch.ones(4, 4, dtype=torch.bool))
    return scores


def test_the_shown_tiles_are_neither_the_best_nor_the_worst():
    errors = {"DC_1": 1, "DC_2": 9, "DC_3": 4, "PHL_1": 2, "PHL_2": 3, "PHL_3": 8}
    assert make_figures.middle_tiles(scores_with_errors(errors)) == ["DC_3", "PHL_2"]


def test_all_pictures_are_drawn_from_a_model_and_its_scores(tiles, tmp_path, monkeypatch):
    network = build("unet", width=8)
    model = tmp_path / "model.safetensors"
    HeightModel(network, 0.25, "unet", {"width": 8}).save(model)
    names = [f"{city}{n}" for city in ("DC_00_0", "NYC_", "PHL_") for n in range(3)]
    result = scores_with_errors({name: i + 1 for i, name in enumerate(names)})
    saved = tmp_path / "test.json"
    saved.write_text(json.dumps({"split": "test", "scores": {"model": result.to_json()}}))
    monkeypatch.setattr(make_figures, "HERO_SIZE", (160, 60))
    out = tmp_path / "assets"
    make_figures.main(["--data", str(tiles), "--model", str(model), "--scores", str(saved),
                       "--hero", "NYC_1", "--out", str(out), "--device", "cpu"])
    assert sorted(p.name for p in out.iterdir()) == [
        "comparison-dark.jpg", "comparison-light.jpg", "hero-dark.jpg", "hero-light.jpg"]
