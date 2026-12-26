import h5py
import numpy as np
import pytest
import torch
from torch import nn

from scripts.evaluate_simple import ColourAndTexture, FittedToTruth, SimpleHeight, fit, main
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel


class Red(nn.Module):
    """Stands for a depth network: it sees the height, but in a unit of its own."""

    multiple = 1

    def forward(self, image):
        return image[:, :1] * 50


@pytest.fixture
def tiles(make_tile):
    """Red tells the height: 0.1 m for each step of red, and 2 m more."""
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        for i in range(4):
            rgb = np.repeat(np.repeat(rng.integers(0, 255, (16, 16, 3), np.uint8), 8, 0), 8, 1)
            height = rgb[..., 0].astype(np.float32) / 10 + 2
            root = make_tile(f"DC_0{i}_0{i}", split, 128, height, np.ones((128, 128)), rgb)
    return root


def test_the_fit_finds_scale_and_offset(tiles):
    model = fit(SimpleHeight(Red()), GamusHeightDataset(tiles, crop_size=None), pixel=0.25)
    tile = GamusHeightDataset(tiles, crop_size=None, split="val")[0]
    guess = model.heights(tile["image"], 0.25)
    assert abs(guess - tile["height"][0]).max() < 0.01


def test_pixels_without_a_height_take_no_part_in_the_fit(tiles):
    for path in (tiles / "heights/train").glob("*.h5"):
        with h5py.File(path, "a") as file:
            file["image"][:40] = -5  # missing, as in Washington
    model = fit(SimpleHeight(Red()), GamusHeightDataset(tiles, crop_size=None), pixel=0.25)
    tile = GamusHeightDataset(tiles, crop_size=None, split="val")[0]
    assert abs(model.heights(tile["image"], 0.25) - tile["height"][0]).max() < 0.01


def test_colour_and_texture_learns_a_height_that_colour_shows(tiles):
    model = fit(SimpleHeight(ColourAndTexture()), GamusHeightDataset(tiles, crop_size=None), 0.25)
    tile = GamusHeightDataset(tiles, crop_size=None, split="val")[1]
    error = model.heights(tile["image"], 0.25) - tile["height"][0]
    assert error.square().mean().sqrt() < 0.5  # the heights themselves spread by 7 m


def test_heights_are_never_below_the_ground():
    simple = SimpleHeight(Red())
    simple.set(torch.tensor([1.0]), torch.tensor(-20.0))
    assert HeightModel(simple, 0.5, "simple").heights(torch.zeros(3, 28, 28), 0.5).min() == 0


def test_the_best_case_is_fitted_to_the_answer_of_each_tile(tiles):
    simple = SimpleHeight(Red())  # not fitted at all
    tile = GamusHeightDataset(tiles, crop_size=None, split="val")[2]
    model = FittedToTruth(HeightModel(simple, 0.25, "red"))
    guess = model.heights_with_answer(tile["image"], 0.25, tile["height"][0], tile["mask"][0])
    assert abs(guess - tile["height"][0]).max() < 0.01


def test_the_closed_test_cannot_be_named():
    with pytest.raises(SystemExit):
        main(["--split", "test"])
