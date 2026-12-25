"""The command that saves a flight as a GIF."""

import numpy as np
import pytest
import torch
from PIL import Image

from scripts import flythrough
from src.flythrough import render_frame
from src.height_model import HeightModel
from src.networks import build


@pytest.fixture
def model(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "model.safetensors"
    HeightModel(build("unet", width=8), 0.5, "unet", {"width": 8}).save(path)
    return path


@pytest.fixture
def spy(monkeypatch):
    drawn = []

    def write_down(rgb, height, camera, size, pixel, *rest):
        drawn.append((height, camera, pixel))
        return render_frame(rgb, height, camera, size, pixel, *rest)

    monkeypatch.setattr(flythrough, "render_frame", write_down)
    return drawn


def fly(*args):
    flythrough.main([*map(str, args), "--frames", "2", "--size", "64", "48", "--device", "cpu"])


def test_a_photo_becomes_an_animation(tmp_path, model):
    noise = np.random.default_rng(0).integers(0, 255, (40, 56, 3), np.uint8)
    Image.fromarray(noise).save(tmp_path / "photo.png")
    fly("--photo", tmp_path / "photo.png", "--model", model, "--out", tmp_path / "a.gif")
    with Image.open(tmp_path / "a.gif") as animation:
        assert animation.n_frames == 2 and animation.size == (64, 48)


def test_measured_and_predicted_heights_are_not_mixed_up(tmp_path, make_tile, model, spy):
    height = np.full((64, 64), 14, np.float32)
    height[50:] = -5  # not measured
    root = make_tile("DC_00_00", split="test", height=height)
    tile = ("--tile", "DC_00_00", "--split", "test", "--data", root, "--out", tmp_path / "a.gif")
    fly(*tile)
    fly(*tile, "--predicted", "--model", model)
    (measured, _, pixel), (predicted, _, _) = spy[0], spy[-1]
    assert measured.max() == 14 and measured.min() == 0
    assert not np.array_equal(measured, predicted)
    assert pixel == 0.25  # the scale of GAMUS. Any other would stretch the houses


def test_the_camera_stays_above_everything_on_a_small_photo(tmp_path, make_tile, spy):
    """A 16 m wide photo of 30 m trees put the version 1 camera inside them."""
    root = make_tile("DC_00_00", height=np.full((64, 64), 30, np.float32))
    fly("--tile", "DC_00_00", "--data", root, "--out", tmp_path / "a.gif")
    assert all(camera.altitude > 35 for _, camera, _ in spy)


@pytest.mark.parametrize("args, problem", [
    (("--photo", "missing.jpg"), "No such file"),
    (("--photo", "photo.png", "--out", "a.mp4"), "gif"),
    (("--photo", "photo.png", "--frames", "0"), "frames"),
    (("--photo", "photo.png", "--metres-per-pixel", "0"), "metres per pixel"),
])
def test_mistakes_are_explained_before_any_work_is_done(tmp_path, monkeypatch, model, args,
                                                        problem):
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (40, 40)).save("photo.png")
    with pytest.raises(SystemExit) as stop:
        flythrough.main([*args, "--model", str(model), "--device", "cpu"])
    assert problem in str(stop.value)
