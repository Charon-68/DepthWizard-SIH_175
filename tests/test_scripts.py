"""The commands from the README, end to end, on tiny made-up tiles."""

import json

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import evaluate, flythrough, train
from src.flythrough import render_frame
from src.model import masked_loss


BLOCK = {"train": 10, "val": 12, "test": 14}  # metres, so a mixed-up split changes the scores
FILL = -5


@pytest.fixture
def trained(make_tile, tmp_path):
    for split, metres in BLOCK.items():
        for n in range(2):
            height = np.zeros((64, 64), np.float32)
            height[16:40, 16:40] = metres
            rgb = np.full((64, 64, 3), 40, np.uint8)
            rgb[16:40, 16:40] = 220
            cls = np.where(height > 0, 3, 1).astype(np.float32)
            height[56:] = FILL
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

    def score(split):
        evaluate.main(["--data", str(root), "--checkpoint", str(run / "best.pt"),
                       "--split", split, "--device", "cpu"])
        return json.loads((run / f"{split}_metrics.json").read_text())

    assert score("val")["U-Net"]["RMSE"] == pytest.approx(min(e["RMSE"] for e in history))

    results = score("test")
    assert results["tiles"] == 2
    assert results["U-Net"]["RMSE"] < results["Same height everywhere"]["RMSE"]
    # The training tiles say buildings are 10 m and ground is 0 m. Here they are 14 m.
    by_class = results["Average height of the true class"]
    assert by_class["RMSE buildings"] == pytest.approx(BLOCK["test"] - BLOCK["train"])
    assert by_class["MAE"] == pytest.approx(4 * 24 * 24 / (56 * 64))
    assert results["Average height of the true class DC"] == by_class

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


def test_flythrough_draws_the_heights_that_were_asked_for(trained, tmp_path, monkeypatch):
    root, run = trained
    drawn = []

    def spy(rgb, height, *args):
        drawn.append(height)
        return render_frame(rgb, height, *args)

    monkeypatch.setattr(flythrough, "render_frame", spy)
    for extra in ([], ["--predicted", "--checkpoint", str(run / "best.pt")]):
        flythrough.main(["--tile", "DC_00_00", "--split", "test", "--data", str(root), "--out",
                         str(tmp_path / "tile.gif"), "--frames", "1", "--size", "64", "48",
                         "--device", "cpu", *extra])
    measured, predicted = drawn
    assert measured.max() == BLOCK["test"] and measured.min() == 0
    assert not np.array_equal(measured, predicted)


def test_training_never_learns_from_missing_heights(make_tile, tmp_path, monkeypatch):
    height = np.full((64, 64), 3, np.float32)
    height[::2] = FILL
    for split in ("train", "val"):
        root = make_tile("DC_00_00", split=split, height=height)
    seen = []

    def spy(prediction, target, mask):
        seen.append((target[mask].unique().tolist(), mask.float().mean().item()))
        return masked_loss(prediction, target, mask)

    monkeypatch.setattr(train, "masked_loss", spy)
    train.main(["--data", str(root), "--out", str(tmp_path), "--steps", "1", "--crop", "32",
                "--batch", "1", "--width", "8", "--device", "cpu"])
    assert seen == [([3], 0.5)]


def test_the_best_weights_are_kept_not_the_last(make_tile, tmp_path, monkeypatch):
    for split in ("train", "val"):
        root = make_tile("DC_00_00", split=split)
    rmse = iter([2.0, 1.0, 3.0])
    monkeypatch.setattr(train, "validate", lambda *_: {"MAE": 0.0, "RMSE": next(rmse)})
    train.main(["--data", str(root), "--out", str(tmp_path), "--steps", "3", "--crop", "32",
                "--batch", "1", "--width", "8", "--validate-every", "1", "--device", "cpu"])
    assert torch.load(tmp_path / "best.pt", weights_only=True)["step"] == 2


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
