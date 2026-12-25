"""The commands from the README, end to end, on tiny made-up tiles."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import evaluate, flythrough, train


@pytest.fixture
def trained(make_tile, tmp_path):
    for split in ("train", "val", "test"):
        for n in range(2):
            height = np.zeros((64, 64), np.float32)
            height[16:40, 16:40] = 10
            rgb = np.full((64, 64, 3), 40, np.uint8)
            rgb[16:40, 16:40] = 220
            cls = np.where(height > 0, 3, 1).astype(np.float32)
            root = make_tile(f"DC_00_{n:02d}", split=split, height=height, rgb=rgb, cls=cls)
    train.main([
        "--data", str(root), "--out", str(tmp_path / "run"), "--steps", "100", "--crop", "32",
        "--batch", "2", "--width", "8", "--lr", "0.005", "--validate-every", "50",
        "--device", "cpu",
    ])
    return root, tmp_path / "run"


def test_train_then_evaluate_then_fly(trained, tmp_path):
    root, run = trained
    history = json.loads((run / "history.json").read_text())
    assert [entry["step"] for entry in history] == [50, 100]

    evaluate.main(["--data", str(root), "--checkpoint", str(run / "best.pt"), "--device", "cpu"])
    results = json.loads((run / "test_metrics.json").read_text())
    assert results["tiles"] == 2
    assert results["U-Net"]["RMSE"] < results["Same height everywhere"]["RMSE"]
    # These tiles only have two flat classes, so knowing the class is enough.
    assert results["Average height of the true class"]["RMSE"] == pytest.approx(0, abs=1e-4)

    photo = tmp_path / "photo.png"
    noise = np.random.default_rng(0).integers(0, 255, (40, 56, 3), np.uint8)
    Image.fromarray(noise).save(photo)
    gif = tmp_path / "photo.gif"
    flythrough.main([
        "--photo", str(photo), "--checkpoint", str(run / "best.pt"), "--out", str(gif),
        "--frames", "3", "--size", "64", "48", "--device", "cpu",
    ])
    with Image.open(gif) as animation:
        assert animation.n_frames == 3 and animation.size == (64, 48)


def test_flythrough_of_a_tile_uses_its_measured_heights(make_tile, tmp_path):
    root = make_tile("DC_00_00", split="test")
    gif = tmp_path / "tile.gif"
    flythrough.main(["--tile", "DC_00_00", "--split", "test", "--data", str(root),
                     "--out", str(gif), "--frames", "2", "--size", "64", "48"])
    assert gif.stat().st_size > 0


def test_training_is_repeatable(make_tile, tmp_path):
    for split in ("train", "val"):
        root = make_tile("DC_00_00", split=split)
    weights = []
    for name in ("a", "b"):
        train.main(["--data", str(root), "--out", str(tmp_path / name), "--steps", "3",
                    "--crop", "32", "--batch", "2", "--width", "8", "--validate-every", "3",
                    "--device", "cpu", "--seed", "5"])
        weights.append(torch.load(tmp_path / name / "best.pt", weights_only=True)["model"])
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
