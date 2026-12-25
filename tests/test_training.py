import json

import h5py
import numpy as np
import pytest
import torch

from scripts import train
from src.gamus_dataset import GamusHeightDataset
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


class Red(torch.nn.Module):
    """A stand-in network that gives the red channel times ten, and notes what it was shown."""

    multiple = 14

    def __init__(self):
        super().__init__()
        self.anything = torch.nn.Parameter(torch.zeros(1))
        self.seen = []

    def forward(self, image):
        self.seen.append(tuple(image.shape[-2:]))
        return image[:, :1] * 10


@pytest.mark.parametrize("shape", [(30, 500), (300, 300), (97, 211), (1, 1), (14, 700)])
def test_windows_join_without_seams_for_any_shape(shape):
    image, model = torch.rand(3, *shape), HeightModel(Red(), 0.5, "red")
    height = model.heights(image, 0.5, window=140, overlap=42)
    assert height.shape == shape
    assert torch.allclose(height, image[0] * 10, atol=1e-4)
    assert all(h % 14 == 0 and w % 14 == 0 and max(h, w) <= 140 for h, w in model.network.seen)


def test_a_coarse_photo_is_enlarged_window_by_window():
    """Enlarging a whole photo first took 7 GB for a common satellite scene."""
    ramp = torch.linspace(0, 1, 300)[None, None].expand(3, 200, 300)
    model = HeightModel(Red(), 0.5, "red")
    steps = []
    height = model.heights(ramp, 2.5, window=140, overlap=42, tell=steps.append)
    assert torch.allclose(height, ramp[0] * 10, atol=0.05)
    assert max(max(shape) for shape in model.network.seen) <= 140 and len(model.network.seen) > 90
    assert steps == sorted(steps) and steps[-1] == 1


def test_pixels_that_are_not_square_are_made_square_for_the_network():
    model = HeightModel(Red(), 0.5, "red")
    model.heights(torch.rand(3, 100, 100), (0.5, 1.0))
    assert model.network.seen == [(112, 210)]  # 100 and 200, padded to multiples of 14


def test_every_tile_is_scored_at_its_own_pixel_size(make_tile):
    root = make_tile("CH_1", split="val")
    for kind, suffix in (("images", "RGB"), ("heights", "AGL"), ("classes", "CLS")):
        with h5py.File(root / kind / "val" / f"CH_1_{suffix}.h5", "a") as file:
            file["image"].attrs["metres_per_pixel"] = 1.0
    model = HeightModel(Red(), 0.5, "red")
    train.score(model, GamusHeightDataset(root, crop_size=None, split="val"))
    assert model.network.seen == [(140, 140)]  # 64 m are 128 pixels of 0.5 m, padded


def test_a_run_that_hit_the_time_limit_gets_the_same_time_again(tiles, tmp_path, monkeypatch):
    """It used to stop again after a single step, for ever."""
    now = iter(range(0, 10**6, 60))  # every look at the clock is a minute later
    monkeypatch.setattr(train.time, "time", lambda: next(now))
    steps = []
    for _ in range(2):
        with pytest.raises(SystemExit, match="Stopped at step"):
            run(tiles, tmp_path / "run", "--steps", "50", "--minutes", "5")
        saved = torch.load(tmp_path / "run/unfinished.pt", weights_only=True)
        steps.append(saved["step"])
    assert steps[1] >= 2 * steps[0] > 2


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


@pytest.mark.parametrize("damage", ["nan", "missing part"])
def test_a_model_file_with_bad_weights_is_refused(tmp_path, damage):
    """Weights that are not numbers would give a height map of nothing, without any message."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    path = tmp_path / "model.safetensors"
    HeightModel(build("unet", width=8), 0.5, "unet", {"width": 8}).save(path)
    with safe_open(path, "pt") as file:
        weights, about = {n: file.get_tensor(n) for n in file.keys()}, file.metadata()  # noqa: SIM118
    name = next(iter(weights))
    if damage == "nan":
        weights[name][0] = float("nan")
    else:
        del weights[name]
    save_file(weights, path, metadata=about)
    with pytest.raises(ValueError, match="damaged"):
        HeightModel.load(path, "cpu")


def test_a_batch_in_two_pieces_teaches_the_same(tiles, tmp_path):
    """Half the memory. The pieces have different numbers of measured pixels, which must count."""
    height = tiles / "heights/train/DC_00_01_AGL.h5"
    with h5py.File(height, "r+") as file:
        file["image"][:, :100] = -5
    run(tiles, tmp_path / "whole", "--steps", "4", "--batch", "4")
    run(tiles, tmp_path / "pieces", "--steps", "4", "--batch", "4", "--pieces", "2")
    whole, pieces = (HeightModel.load(tmp_path / n / "model.safetensors", "cpu")
                     for n in ("whole", "pieces"))
    change = torch.cat([(a - b).abs().flatten() for a, b in zip(
        whole.network.parameters(), pieces.network.parameters(), strict=True)])
    # Adam turns rounding into a small step where a slope is almost zero, in a few weights.
    assert change.max() < 1e-3 and (change > 1e-4).float().mean() < 0.001


def test_pieces_are_refused_when_the_network_mixes_photos_of_a_batch(tiles, tmp_path):
    with pytest.raises(SystemExit, match="pieces"):
        run(tiles, tmp_path / "run", "--steps", "2", "--pieces", "2", "--network", "resnet34")
