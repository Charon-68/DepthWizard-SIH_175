import json

import numpy as np
import pytest
import torch

from scripts import train
from src.height_model import HeightModel
from src.networks import build


@pytest.fixture
def tiles(make_tile):
    """Bright squares are 12 m tall, dark ground is 0 m: easy to learn."""
    for i in range(4):
        tall = np.zeros((160, 160), bool)
        tall[20 * i:20 * i + 60, 40:110] = True
        rgb = np.where(tall[..., None], 230, 40).astype(np.uint8).repeat(3, -1)
        for split in ("train", "val"):
            root = make_tile(f"DC_0{i}_01", split=split, size=160, rgb=rgb,
                             height=np.where(tall, 12, 0).astype(np.float32))
    return root


def run(tiles, out, *more):
    return train.main([
        "--data", str(tiles), "--out", str(out), "--network", "unet", "--width", "8",
        "--crop", "64", "--batch", "2", "--device", "cpu", "--workers", "0", "--blur", "0",
        "--validate-every", "1000", *more])


def test_training_learns_an_easy_scene(tiles, tmp_path):
    run(tiles, tmp_path / "run", "--steps", "60", "--lr", "3e-3")
    history = json.loads((tmp_path / "run/history.json").read_text())
    scores = json.loads((tmp_path / "run/val_scores.json").read_text())
    assert history[-1]["RMSE"] < 4  # always guessing the mean gives 5.4
    assert len(scores["tiles"]) == 4


def test_a_stopped_run_resumes_to_the_same_weights(tiles, tmp_path):
    options = ("--steps", "8", "--save-every", "3")
    run(tiles, tmp_path / "whole", *options)
    with pytest.raises(SystemExit, match="Run the same command again"):
        run(tiles, tmp_path / "parts", *options, "--stop-after", "5")
    run(tiles, tmp_path / "parts", *options)
    whole, parts = (HeightModel.load(tmp_path / n / "model.safetensors", "cpu")
                    for n in ("whole", "parts"))
    for a, b in zip(whole.network.parameters(), parts.network.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_resuming_with_other_settings_is_refused(tiles, tmp_path):
    with pytest.raises(SystemExit):
        run(tiles, tmp_path / "run", "--steps", "8", "--save-every", "2", "--stop-after", "4")
    with pytest.raises(SystemExit, match="lr"):
        run(tiles, tmp_path / "run", "--steps", "8", "--lr", "0.5")


def test_a_finished_run_is_not_overwritten(tiles, tmp_path):
    run(tiles, tmp_path / "run", "--steps", "2")
    before = (tmp_path / "run/model.safetensors").read_bytes()
    with pytest.raises(SystemExit, match="finished"):
        run(tiles, tmp_path / "run", "--steps", "2", "--seed", "1")
    assert (tmp_path / "run/model.safetensors").read_bytes() == before


def test_model_file_keeps_weights_and_description(tmp_path):
    model = HeightModel(build("unet", width=8).eval(), pixel=0.5, options={"width": 8},
                        name="unet", notes={"steps": 7})
    model.save(tmp_path / "m.safetensors")
    again = HeightModel.load(tmp_path / "m.safetensors", "cpu")
    assert again.pixel == 0.5 and again.name == "unet" and again.notes == {"steps": 7}
    photo = torch.rand(3, 70, 90)
    change = (model.heights(photo, 0.5) - again.heights(photo, 0.5)).abs()
    assert change.mean() < 0.01 and change.max() < 0.1  # metres, from storing half precision


@pytest.mark.parametrize("pixel", [0.1, 0.33, 0.5, 1.7])
def test_heights_come_back_at_the_size_of_the_photo(pixel):
    model = HeightModel(build("unet", width=8).eval(), pixel=0.5, options={"width": 8},
                        name="unet")
    assert model.heights(torch.rand(3, 75, 130), pixel).shape == (75, 130)


def test_a_damaged_model_file_is_explained(tmp_path):
    path = tmp_path / "m.safetensors"
    path.write_bytes(b"this is not a model")
    with pytest.raises(ValueError, match="not a DepthWizard model"):
        HeightModel.load(path, "cpu")


def test_large_errors_count_more_with_a_wide_huber():
    truth, mask = torch.zeros(1, 1, 8, 8), torch.ones(1, 1, 8, 8, dtype=torch.bool)
    small, large = truth + 1, truth + 10
    ratio = [train.height_loss(large, truth, mask, d) / train.height_loss(small, truth, mask, d)
             for d in (1.0, 10.0)]
    assert ratio[0] < 25 < 90 < ratio[1]


def test_slope_loss_prefers_a_sharp_wall_and_ignores_missing_pixels():
    truth = torch.zeros(1, 1, 16, 16)
    truth[..., 8:] = 10
    ramp = torch.linspace(0, 10, 16).expand(1, 1, 16, 16)
    mask = torch.ones_like(truth, dtype=torch.bool)
    assert train.slope_loss(truth, truth, mask) == 0
    assert train.slope_loss(ramp, truth, mask) > 0.3
    broken = truth.clone()
    broken[..., 3:5] = 1e4
    mask[..., 3:5] = False
    assert train.slope_loss(truth, torch.where(mask, truth, broken), mask) == 0
