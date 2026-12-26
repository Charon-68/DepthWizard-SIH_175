"""
How often is the list of buildings right?

  --fit    fits the rule for the looks of a roof on every 16th American training tile, with their
           true heights and classes, and prints the numbers for `src/buildings.py`

Without it, the 60 American validation tiles are scored: their classes say what is a building.
A listed building is right when at least half of it is one. A true one of 20 square metres or
more is found when at least half of it is in the list.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import buildings
from src.crops import resample
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device

BUILDING, TILE_PIXEL = 3, 0.25


def american(data: Path, split: str) -> tuple[GamusHeightDataset, list[int]]:
    tiles = GamusHeightDataset(data, crop_size=None, split=split)
    return tiles, [i for i, name in enumerate(tiles.sample_ids) if not name.startswith("CH")]


def fit(looks: np.ndarray, roof: np.ndarray) -> np.ndarray:
    """Logistic regression by Newton's method, with a slight pull towards zero."""
    weights = np.zeros(len(looks))
    for _ in range(12):
        chance = 1 / (1 + np.exp(-weights @ looks))
        sure = chance * (1 - chance) + 1e-6
        weights += np.linalg.solve((looks * sure) @ looks.T + 0.01 * np.eye(len(looks)),
                                   looks @ (roof - chance) - 0.01 * weights)
    return weights


def fit_on_tiles(data: Path, step: int) -> np.ndarray:
    tiles, places = american(data, "train")
    looks, roof = [], []
    for i in places[::step]:
        tile = tiles[i]
        image = resample(tile["image"], (512, 512))
        high = tile["height"][0, ::2, ::2] > buildings.RAISED
        looks.append(buildings.looks(image)[:, high][:, ::5].numpy())
        roof.append((tile["class"][0, ::2, ::2][high][::5] == BUILDING).numpy())
    return fit(np.concatenate(looks, 1).astype(np.float64), np.concatenate(roof))


def score(found: np.ndarray, height: np.ndarray, truth: np.ndarray, roof: np.ndarray) -> dict:
    """Counts for one tile. All arrays are [H, W] cells, `roof` is True on true buildings."""
    listed, number = buildings.pieces(found)
    real, true_number = buildings.pieces(
        buildings.features.sieve(roof.astype(np.uint8), buildings.LEAST, connectivity=4) == 1)
    both = found & (true_number > 0)
    right = np.bincount(number[both], minlength=len(listed) + 1)[1:] * 2 >= \
        np.bincount(number.ravel(), minlength=len(listed) + 1)[1:]
    seen = np.bincount(true_number[both], minlength=len(real) + 1)[1:] * 2 >= \
        np.bincount(true_number.ravel(), minlength=len(real) + 1)[1:]
    errors = [float(np.median(height[number == i + 1]) - np.nanmedian(truth[number == i + 1]))
              for i in np.flatnonzero(right)]
    return {"listed": len(listed), "right": int(right.sum()), "true": len(real),
            "found": int(seen.sum()), "errors": errors}


def summary(tiles: list[dict]) -> dict:
    listed, right, true, found = (sum(t[k] for t in tiles)
                                  for k in ("listed", "right", "true", "found"))
    errors = np.array([e for t in tiles for e in t["errors"]])
    return {"tiles": len(tiles), "listed": listed, "of these buildings": right / max(listed, 1),
            "true": true, "of these found": found / max(true, 1),
            "height MAE": float(np.abs(errors).mean()) if len(errors) else None,
            "height bias": float(errors.mean()) if len(errors) else None}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--pixel", type=float, default=0.5, help="metres per pixel of the photos")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.fit:
        print(np.array2string(fit_on_tiles(args.data, 16), precision=3, separator=", "))
        return
    model = HeightModel.load(args.model, pick_device())
    tiles, places = american(args.data, "val")
    cities = {}
    side = round(1024 * TILE_PIXEL / args.pixel)
    for i in places:
        tile = tiles[i]
        photo = resample(tile["image"], (side, side))
        height = resample(model.heights(photo, args.pixel)[None], (512, 512))[0]
        found = buildings.roofs(resample(photo, (512, 512)), height)
        cities.setdefault(tile["sample_id"][:3].strip("_"), []).append(score(
            found, height.numpy(), torch.where(tile["mask"] > 0, tile["height"], torch.nan)[
                0, ::2, ::2].numpy(), tile["class"][0, ::2, ::2].numpy() == BUILDING))
    result = {"all": summary([t for city in cities.values() for t in city]),
              **{name: summary(city) for name, city in cities.items()}}
    for name, row in result.items():
        print(f"{name:4}", ", ".join(f"{key} {value:.2f}" if isinstance(value, float) else
                                     f"{key} {value}" for key, value in row.items()))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), "utf-8")


if __name__ == "__main__":
    main()
