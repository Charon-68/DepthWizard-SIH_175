"""
Random training crops that always show the ground at the same scale.

Heights can only be learned in metres if a pixel means the same length everywhere, so each crop
is resampled to one pixel size. Crop number i depends only on the seed and on i. That makes a
run repeatable, and lets a stopped run go on with exactly the data it would have seen.
"""

from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.gamus_dataset import MISSING_BELOW, GamusHeightDataset

GAMUS_PIXEL = 0.33  # metres, as published for all three cities
TRIES = 4  # places compared when a tall crop is wanted


def pixel_size(layer: h5py.Dataset) -> float:
    """Tiles that this project made from other sources carry their own pixel size."""
    return float(layer.attrs.get("metres_per_pixel", GAMUS_PIXEL))


def resample(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize a [C, H, W] photo. Shrinking averages pixels, so no pattern appears."""
    return F.interpolate(image[None], size=size, mode="bilinear", antialias=True)[0]


def recolour(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Other cameras, seasons and hazes: brightness, contrast, gamma, tint and saturation."""
    grey = image.mean(0, keepdim=True)
    image = grey + (image - grey) * rng.uniform(0.3, 1.3)
    image = (image - image.mean()) * rng.uniform(0.7, 1.35) + image.mean()
    image = image * torch.from_numpy(rng.uniform(0.9, 1.1, (3, 1, 1)).astype(np.float32))
    image = image + rng.uniform(-0.12, 0.12)
    return image.clamp(0, 1) ** rng.uniform(0.75, 1.35)


class RandomCrops(Dataset):
    """
    size    side of a crop in pixels
    pixel   metres per pixel of the crop
    count   how many crops there are, usually steps x batch size
    zoom    the scale is off by up to this factor, because a user's scale is never exact
    tall    chance to compare a few places and keep the one with the tallest things
    blur    chance to lose detail, as in a photo with pixels up to four times larger
    """

    def __init__(self, root: str | Path, size: int, pixel: float, count: int, seed: int = 0,
                 zoom: float = 1.2, tall: float = 0.0, blur: float = 0.3, recolour: bool = True,
                 split: str = "train"):
        self.tiles = GamusHeightDataset(root, crop_size=None, split=split)
        self.size, self.pixel, self.count, self.seed = size, pixel, count, seed
        self.zoom, self.tall, self.blur, self.recolour = zoom, tall, blur, recolour
        self.places = defaultdict(list)
        for name in self.tiles.sample_ids:
            self.places[name.split("_")[0]].append(name)
        self.tallness = {n: self._tallness(n) for n in self.tiles.sample_ids} if tall else {}

    def __len__(self) -> int:
        return self.count

    def _height_file(self, name: str) -> Path:
        return self.tiles.height_dir / f"{name}_AGL.h5"

    def _tallness(self, name: str, cells: int = 16) -> np.ndarray:
        """The mean height in each cell of a coarse grid, to look up tall places quickly."""
        with h5py.File(self._height_file(name)) as file:
            height = np.clip(np.nan_to_num(file["image"][:], nan=0), 0, None)
        step = [max(1, side // cells) for side in height.shape]
        height = height[: step[0] * cells, : step[1] * cells]
        return height.reshape(-1, step[0], height.shape[1] // step[1], step[1]).mean((1, 3))

    def _draw(self, i: int) -> tuple[np.random.Generator, str]:
        rng = np.random.default_rng((self.seed, i))
        city = sorted(self.places)[rng.integers(len(self.places))]
        return rng, self.places[city][rng.integers(len(self.places[city]))]

    def place(self, i: int) -> str:
        """The city that crop i comes from."""
        return self._draw(i)[1].split("_")[0]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        if not 0 <= i < self.count:
            raise IndexError(i)  # this is what ends a plain for loop
        rng, name = self._draw(i)
        with h5py.File(self.tiles.photos[name]) as photo, \
                h5py.File(self._height_file(name)) as heights:
            layer = photo["image"]
            rows, columns = layer.shape[:2]
            zoom = np.exp(rng.uniform(-1, 1) * np.log(self.zoom))
            side = round(self.size * self.pixel / pixel_size(layer) * zoom)
            side = min(side, rows, columns)
            corners = rng.integers(0, (rows - side + 1, columns - side + 1), (TRIES, 2))
            top, left = corners[0]
            if rng.random() < self.tall:
                top, left = max(corners, key=lambda c: self._around(name, c, side, rows, columns))
            turns, flip = int(rng.integers(4)), rng.random() < 0.5
            window = np.s_[top:top + side, left:left + side]
            image = torch.from_numpy(layer[window]).permute(2, 0, 1).float() / 255
            height = torch.from_numpy(heights["image"][window].astype(np.float32))[None]

        # Heights take the nearest measured value: averaging would invent slopes at every wall.
        height = F.interpolate(height[None], size=(self.size,) * 2, mode="nearest-exact")[0]
        mask = torch.isfinite(height) & (height > MISSING_BELOW)
        image = resample(image, (self.size,) * 2)
        if rng.random() < self.blur:
            small = round(self.size / rng.uniform(1.2, 4))
            image = resample(resample(image, (small, small)), (self.size,) * 2)
        if self.recolour:
            image = recolour(image, rng)

        layers = torch.cat([image, torch.where(mask, height, 0), mask.float()])
        layers = torch.rot90(layers, turns, (1, 2))
        if flip:
            layers = layers.flip(2)
        return {"image": layers[:3].contiguous().clamp(0, 1), "height": layers[3:4].contiguous(),
                "mask": layers[4:].contiguous() > 0.5}

    def _around(self, name, corner, side, rows, columns) -> float:
        cells = self.tallness[name]
        scale = np.array(cells.shape) / (rows, columns)
        (top, left), (bottom, right) = np.floor(corner * scale), np.ceil((corner + side) * scale)
        return float(cells[int(top):int(bottom), int(left):int(right)].mean())
