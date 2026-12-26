"""
Random training crops that always show the ground at the same scale.

Heights can only be learned in metres if a pixel means the same length everywhere, so each crop
is resampled to one pixel size. Crop number i depends only on the seed and on i. That makes a
run repeatable, and lets a stopped run go on with exactly the data it would have seen.
"""

import os
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.gamus_dataset import MISSING_BELOW, GamusHeightDataset, photo_lean, pixel_size

TRIES = 4  # places compared when a tall crop is wanted

# What a pixel shows, from the GAMUS class ids 0 to 6 (see src/scores.py). 0 is "other".
KINDS = ("ground", "building", "tree")
UNKNOWN = 255
KIND_OF_CLASS = np.full(256, UNKNOWN, np.uint8)
KIND_OF_CLASS[[1, 2, 4, 5]], KIND_OF_CLASS[3], KIND_OF_CLASS[6] = 0, 1, 2


def read_strips(path: Path) -> dict[str, list[tuple[str, int, int]]]:
    found = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            name, kind, first, last = line.split()
            found[name].append((kind, int(first), int(last)))
    return dict(found)


def resample(image: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize a [C, H, W] photo. Shrinking averages pixels, so no pattern appears."""
    return F.interpolate(image[None], size=size, mode="bilinear", antialias=True)[0]


def recolour(image: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """
    Other cameras, seasons and hazes: brightness, contrast, gamma, tint and strength of colour.
    About one photo in eight becomes grey, as from a panchromatic satellite.
    """
    strength = max(0, rng.uniform(-0.2, 1.3))
    grey = image.mean(0, keepdim=True)
    image = grey + (image - grey) * strength
    image = (image - image.mean()) * rng.uniform(0.7, 1.35) + image.mean()
    tint = rng.uniform(0.9, 1.1, (3, 1, 1)).astype(np.float32)
    image = image * torch.from_numpy(tint if strength else tint[:1])
    image = image + rng.uniform(-0.12, 0.12)
    return image.clamp(0, 1) ** rng.uniform(0.75, 1.35)


class RandomCrops(Dataset):
    """
    size    side of a crop in pixels
    pixel   metres per pixel of the crop
    count   how many crops there are, usually steps x batch size
    zoom    the scale is off by up to this factor, because a user's scale is never exact
    tall    chance to compare a few places and keep the one with the tallest things
    blur    chance to lose detail, as in a photo with larger pixels
    coarsest  the largest such pixels, in metres
    shares  how often a source is drawn compared with the others, for example {"CH": 2}. The
            source is the part of a tile's name before the first underscore. Default: 1
    kinds   also tell what each pixel shows: a number of KINDS, or UNKNOWN
    strips  a list made by scripts/check_strips.py: heights in these strips count as missing

    Besides the photo, its heights and their mask, every crop tells
    sharpness   the pixel size, in metres, that the photo's detail corresponds to
    lean        how many metres the top of a thing lies down and right of its foot in the
                crop, for each metre of height. NaN if unknown
    """

    def __init__(self, root: str | Path, size: int, pixel: float, count: int, seed: int = 0,
                 zoom: float = 1.2, tall: float = 0.0, blur: float = 0.3, recolour: bool = True,
                 split: str = "train", coarsest: float = 2.0, shares: dict | None = None,
                 kinds: bool = False, strips: Path | None = None):
        self.tiles = GamusHeightDataset(root, crop_size=None, split=split)
        self.size, self.pixel, self.count, self.seed = size, pixel, count, seed
        self.zoom, self.tall, self.blur, self.recolour = zoom, tall, blur, recolour
        self.coarsest, self.kinds = coarsest, kinds
        self.strips = read_strips(strips) if strips else {}
        self.places = defaultdict(list)
        for name in self.tiles.sample_ids:
            self.places[name.split("_")[0]].append(name)
        if strangers := set(shares or {}) - set(self.places):
            raise ValueError(f"no training tiles from {', '.join(sorted(strangers))}. There are "
                             f"tiles from {', '.join(sorted(self.places))}")
        weights = np.array([float((shares or {}).get(place, 1)) for place in sorted(self.places)])
        self.chances = weights / weights.sum()
        self.tallness = self._all_tallness() if tall else {}

    def __len__(self) -> int:
        return self.count

    def _height_file(self, name: str) -> Path:
        return self.tiles.height_dir / f"{name}_AGL.h5"

    def _all_tallness(self) -> dict[str, np.ndarray]:
        """Reading thousands of tiles takes minutes, so the result is kept next to them."""
        kept = self.tiles.data_root / f"tallness_{self.tiles.split}.npz"
        known = {}
        if kept.exists():
            with np.load(kept) as file:
                known = dict(file)
        keys = {}
        for name in self.tiles.sample_ids:
            state = self._height_file(name).stat()
            keys[name] = f"{name} {state.st_size} {state.st_mtime_ns}"  # new if the file changed
        found = {key: known[key] if key in known else self._tallness(name)
                 for name, key in keys.items()}
        if found.keys() - known.keys():
            unfinished = kept.with_name(f"{kept.stem}_{os.getpid()}.npz")
            np.savez(unfinished, **found)
            unfinished.replace(kept)
        return {name: found[key] for name, key in keys.items()}

    def _tallness(self, name: str, cells: int = 16) -> np.ndarray:
        """The mean height in each cell of a coarse grid, to look up tall places quickly."""
        with h5py.File(self._height_file(name)) as file:
            height = np.clip(np.nan_to_num(file["image"][:], nan=0), 0, None)
        step = [max(1, side // cells) for side in height.shape]
        height = height[: step[0] * cells, : step[1] * cells]
        return height.reshape(-1, step[0], height.shape[1] // step[1], step[1]).mean((1, 3))

    def _draw(self, i: int) -> tuple[np.random.Generator, str]:
        rng = np.random.default_rng((self.seed, i))
        city = sorted(self.places)[rng.choice(len(self.places), p=self.chances)]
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
            sharpness = max(pixel_size(layer), self.pixel)
            side = round(self.size * self.pixel / pixel_size(layer) * zoom)
            side = min(side, rows, columns)
            corners = rng.integers(0, (rows - side + 1, columns - side + 1), (TRIES, 2))
            top, left = corners[0]
            if rng.random() < self.tall:
                top, left = max(corners, key=lambda c: self._around(name, c, side, rows, columns))
            turns, flip = int(rng.integers(4)), rng.random() < 0.5
            window = np.s_[top:top + side, left:left + side]
            image = torch.from_numpy(layer[window]).permute(2, 0, 1).float() / 255
            height = heights["image"][window].astype(np.float32)
            for kind, first, last in self.strips.get(name, ()):
                start, lines = (top, height) if kind == "rows" else (left, height.T)
                lines[max(first - start, 0):max(last - start, 0)] = np.nan
            height = torch.from_numpy(height)[None]
            down, across = (n * self.size / side * self.pixel for n in photo_lean(layer))
        kind = np.full((side, side), UNKNOWN, np.uint8)
        if self.kinds:
            with h5py.File(self.tiles.class_dir / f"{name}_CLS.h5") as classes:
                kind = KIND_OF_CLASS[classes["image"][window].astype(np.uint8)]
        kind = torch.from_numpy(kind)[None].float()

        # Heights take the nearest measured value: averaging would invent slopes at every wall.
        height, kind = F.interpolate(torch.cat([height, kind])[None], size=(self.size,) * 2,
                                     mode="nearest-exact")[0].split(1)
        mask = torch.isfinite(height) & (height > MISSING_BELOW)
        image = resample(image, (self.size,) * 2)
        if rng.random() < self.blur:
            weaker = np.exp(rng.uniform(np.log(1.2), np.log(self.coarsest / self.pixel)))
            sharpness = max(sharpness, self.pixel * weaker)
            small = max(1, round(self.size / weaker))
            image = resample(resample(image, (small, small)), (self.size,) * 2)
        if self.recolour:
            image = recolour(image, rng)

        layers = torch.cat([image, torch.where(mask, height, 0).clamp(min=0), mask.float(), kind])
        layers = torch.rot90(layers, turns, (1, 2))
        for _ in range(turns):
            down, across = -across, down
        if flip:
            layers, across = layers.flip(2), -across
        return {"image": layers[:3].contiguous().clamp(0, 1), "height": layers[3:4].contiguous(),
                "mask": layers[4:5].contiguous() > 0.5, "kind": layers[5:].long(),
                "sharpness": torch.tensor(sharpness, dtype=torch.float32),
                "lean": torch.tensor([down, across], dtype=torch.float32)}

    def _around(self, name, corner, side, rows, columns) -> float:
        cells = self.tallness[name]
        scale = np.array(cells.shape) / (rows, columns)
        (top, left), (bottom, right) = np.floor(corner * scale), np.ceil((corner + side) * scale)
        return float(cells[int(top):int(bottom), int(left):int(right)].mean())
