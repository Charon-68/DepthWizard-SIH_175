"""
Error measures that are easy to picture, next to RMSE and mean error.

    python -m scripts.evaluate_limits runs/final/model.safetensors --scenes data/scenes
    python -m scripts.evaluate_limits runs/final/model.safetensors --data data/training

  median       half of the pixels are closer than this. A few towers hardly change it
  LE90         90% of the pixels are closer than this, the usual figure for elevation models
  within 2 m   the share of pixels that is at most so far off

Scenes: surface above sea level against laser, next to the elevation model alone. Tiles (--data):
height above ground. Only for places that may be looked at more than once, so not for the test.
The ranges hold 95% of 1,000 redraws of the scenes or tiles.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_scenes import ALONE
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
from src.terrain import on_photo_grid, read_elevation

CELL, CELLS = 0.01, 10_000  # steps of 1 cm. The last one holds all errors above 100 m
LIMITS = (1, 2, 5)  # metres
MEASURES = ("median", "LE90", *(f"within {metres} m" for metres in LIMITS))


def _measure(name: str, counts: np.ndarray) -> np.ndarray:
    """`counts` ends in the cells. Gives metres, or a share between 0 and 1."""
    reached = counts.cumsum(-1)
    total = reached[..., -1:]
    if name.startswith("within"):
        return reached[..., round(float(name.split()[1]) / CELL) - 1] / total[..., 0]
    share = {"median": 0.5, "LE90": 0.9}[name]
    return ((reached >= share * total).argmax(-1) + 1) * CELL


class ErrorCounts:
    """How many pixels of each tile are how far off."""

    def __init__(self):
        self.tiles: dict[str, np.ndarray] = {}

    def add(self, tile: str, guess, truth, mask) -> None:
        guess, truth, mask = (np.asarray(x).squeeze() for x in (guess, truth, mask))
        error = np.abs(guess[mask].astype(np.float64) - truth[mask])
        # The tiny step back keeps an error of exactly 1 m within 1 m.
        cell = np.clip(np.ceil(error / CELL - 1e-6) - 1, 0, CELLS - 1).astype(int)
        self.tiles[tile] = np.bincount(cell, minlength=CELLS)

    def places(self) -> list[str]:
        return sorted({tile.split("_")[0] for tile in self.tiles})

    def _table(self, place: str | None) -> np.ndarray:
        return np.stack([self.tiles[t] for t in sorted(self.tiles)
                         if place in (None, t.split("_")[0])])

    def summary(self, place: str | None = None) -> dict[str, float]:
        counts = self._table(place).sum(0)
        return {name: float(_measure(name, counts)) for name in MEASURES} \
            | {"pixels": int(counts.sum())}

    def interval(self, name: str, place=None, rounds=1000, seed=0) -> tuple[float, float]:
        """The range that holds 95% of the redraws, each place redrawn on its own."""
        rng, total = np.random.default_rng(seed), 0
        for one in [place] if place else self.places():
            table = self._table(one).astype(np.float32)
            drawn = rng.multinomial(len(table), np.full(len(table), 1 / len(table)), rounds)
            total = total + drawn.astype(np.float32) @ table
        low, high = np.percentile(_measure(name, total.astype(np.float64)), (2.5, 97.5))
        return float(low), float(high)

    def to_json(self) -> dict:
        """Most cells are empty, so only the others are written."""
        return {tile: {int(i): int(counts[i]) for i in np.flatnonzero(counts)}
                for tile, counts in self.tiles.items()}

    @classmethod
    def from_json(cls, saved: dict) -> "ErrorCounts":
        found = cls()
        for tile, cells in saved.items():
            found.tiles[tile] = np.zeros(CELLS, int)
            for cell, count in cells.items():
                found.tiles[tile][int(cell)] = count
        return found


def score_scenes(root: Path, split: str, models: dict) -> dict[str, ErrorCounts]:
    counts = {name: ErrorCounts() for name in (ALONE, *models)}
    for path in sorted(root.glob("*/scene.json")):
        about = json.loads(path.read_text("utf-8"))
        if about["request"]["split"] != split:
            continue
        tile = f"{about['request']['landscape']}_{about['request']['name']}"
        photo, elevation = (read_photo(path.parent / "photo.tif"),
                            read_elevation(path.parent / "dem.tif"))
        laser = on_photo_grid(read_elevation(path.parent / "dsm.tif"), photo, fill=False) \
            + about["height_system"]["egm2008_minus_national_predicted_m"]
        for name, model in models.items():
            result = estimate(photo, model, elevation)
            for who, guess in ((name, result.surface), (ALONE, result.coarse)):
                counts[who].add(tile, guess, laser, np.isfinite(guess) & np.isfinite(laser))
    return counts


def score_tiles(data: Path, split: str, models: dict) -> dict[str, ErrorCounts]:
    counts = {name: ErrorCounts() for name in models}
    tiles = GamusHeightDataset(data, crop_size=None, split=split)
    for i in range(len(tiles)):
        tile = tiles[i]
        for name, model in models.items():
            counts[name].add(tile["sample_id"], model.heights(
                tile["image"], tile["metres_per_pixel"]), tile["height"], tile["mask"])
    return counts


def show(title: str, counts: dict[str, ErrorCounts]) -> None:
    first = next(iter(counts.values()))
    print(f"\n{title}: {len(first.tiles)} places")
    print(f"{'':36}" + "".join(f"{name:>24}" for name in MEASURES))
    for place in (None, *first.places()):
        for name, found in counts.items():
            values, cells = found.summary(place), []
            for measure in MEASURES:
                ends = (values[measure], *found.interval(measure, place))
                one, low, high = (f"{v:.0%}" if measure.startswith("within") else f"{v:.2f}"
                                  for v in ends)
                cells.append(f"{one} ({low} to {high})")
            print(f"{place or 'all':12}{name:24}" + "".join(f"{cell:>24}" for cell in cells))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Median error, LE90 and shares within limits.")
    parser.add_argument("models", type=Path, nargs="+")
    parser.add_argument("--scenes", type=Path, help="folder with laser scenes")
    parser.add_argument("--data", type=Path, help="folder with tiles")
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--out", type=Path, help="where to keep the result")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if not (args.scenes or args.data):
        parser.error("name a folder with --scenes or --data")
    models = {p.parent.name if p.stem == "model" else p.stem: HeightModel.load(p, args.device)
              for p in args.models}
    found = {}
    if args.scenes:
        found["scenes"] = score_scenes(args.scenes, args.split, models)
        show("Surface against laser", found["scenes"])
    if args.data:
        found["tiles"] = score_tiles(args.data, args.split, models)
        show("Height above ground", found["tiles"])
    if args.out:
        args.out.write_text(json.dumps({kind: {name: c.to_json() for name, c in part.items()}
                                        for kind, part in found.items()}), "utf-8")


if __name__ == "__main__":
    main()
