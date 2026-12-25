"""
Score height models on tiles they have never seen, next to two simple guesses.

    python -m scripts.evaluate --split val runs/v1.safetensors runs/v2/model.safetensors
    python -m scripts.evaluate --split val runs/v2/model.safetensors --also-at 0.6 1.2 2.5
    python -m scripts.evaluate --show scores/test.json      # print saved scores again

Every tile is scored at its full resolution. The ranges hold 95% of 2,000 random redraws of the
tiles, so they say how much the result depends on which tiles happened to be picked.
"""

import argparse
import json
from pathlib import Path

import torch

from src.crops import resample
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel
from src.metrics import pick_device
from src.scores import GROUPS, TileScores, compare

CONSTANT, BY_CLASS = "same height everywhere", "average of the true class"


def training_averages(data: Path) -> tuple[float, torch.Tensor]:
    """Average height of all training pixels, and of each class."""
    tiles = GamusHeightDataset(data, crop_size=None, split="train")
    count, total = torch.zeros(7, dtype=torch.double), torch.zeros(7, dtype=torch.double)
    for i in range(len(tiles)):
        tile = tiles[i]
        classes, height = tile["class"][tile["mask"]], tile["height"][tile["mask"]]
        count += torch.bincount(classes, minlength=7)
        total += torch.bincount(classes, height.double(), minlength=7)
    average = total.sum() / count.sum()
    return average.item(), torch.where(count > 0, total / count.clamp(min=1), average).float()


def score(data: Path, split: str, models: dict[str, HeightModel], coarser=()):
    """Scores by name, and for each coarser pixel size again, with a photo reduced to it."""
    tiles = GamusHeightDataset(data, crop_size=None, split=split)
    average, by_class = training_averages(data)
    scores = {name: TileScores() for name in (CONSTANT, BY_CLASS, *models)}
    reduced = {pixel: {name: TileScores() for name in models} for pixel in coarser}
    for i in range(len(tiles)):
        tile = tiles[i]
        guesses = {CONSTANT: torch.full_like(tile["height"], average),
                   BY_CLASS: by_class[tile["class"]]}
        for name, model in models.items():
            guesses[name] = model.heights(tile["image"], tile["metres_per_pixel"])
        for name, guess in guesses.items():
            scores[name].add(tile["sample_id"], guess, tile["height"], tile["mask"], tile["class"])
        shape = tile["image"].shape[-2:]
        for pixel, by_model in reduced.items():
            size = [round(side * tile["metres_per_pixel"] / pixel) for side in shape]
            photo = resample(tile["image"], tuple(size))
            for name, model in models.items():
                guess = resample(model.heights(photo, pixel)[None], shape)
                by_model[name].add(tile["sample_id"], guess, tile["height"], tile["mask"],
                                   tile["class"])
        print(f"\r{i + 1}/{len(tiles)} tiles", end="", flush=True)
    print("\r", end="")
    return scores, reduced


def show(split: str, scores: dict[str, TileScores], reduced: dict) -> None:
    first = next(iter(scores.values()))
    places = (None, *first.places())
    print(f"{split}: {len(first.tiles)} tiles. Errors in metres, lower is better.")
    print(f"\n{'RMSE':32}" + "".join(f"{place or 'all tiles':>22}" for place in places))
    for name, result in scores.items():
        cells = []
        for place in places:
            low, high = result.interval("RMSE", place=place)
            cells.append(f"{result.summary(place)['all']['RMSE']:.2f} ({low:.2f} to {high:.2f})")
        print(f"{name:32}" + "".join(f"{cell:>22}" for cell in cells))
    for metric in ("RMSE", "MAE", "bias"):
        print(f"\n{metric + ', all tiles':26}" + "".join(f"{group:>16}" for group in GROUPS))
        for name, result in scores.items():
            values = (result.summary()[group][metric] for group in GROUPS)
            print(f"{name:26}" + "".join(f"{'-' if v is None else format(v, '.2f'):>16}"
                                         for v in values))
    models = [name for name in scores if name not in (CONSTANT, BY_CLASS)]
    for old in (BY_CLASS, *models[-2:-1]):
        new = models[-1]
        print(f"\n{new} against {old}: change in RMSE (below zero is better)")
        for place in places:
            change = compare(scores[old], scores[new], "RMSE", place=place)
            print(f"  {place or 'all tiles':12}{change['difference']:+.2f}"
                  f"  ({change['low']:+.2f} to {change['high']:+.2f})")
    for pixel, by_model in reduced.items():
        print(f"\nPhotos reduced to {pixel} m per pixel, RMSE: " + ", ".join(
            f"{name} {result.summary()['all']['RMSE']:.2f}" for name, result in by_model.items()))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score height models.")
    parser.add_argument("models", type=Path, nargs="*", help="model files, the oldest first")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--out", type=Path, help="where to keep the scores (scores/<split>.json)")
    parser.add_argument("--show", type=Path, metavar="FILE", help="print saved scores and stop")
    parser.add_argument("--also-at", type=float, nargs="*", default=[], metavar="METRES",
                        help="score again with photos reduced to these pixel sizes")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if args.show:
        saved = json.loads(args.show.read_text())
        scores, *reduced = ({name: TileScores.from_json(s) for name, s in part.items()}
                            for part in (saved["scores"], *saved["coarser"].values()))
        show(saved["split"], scores, dict(zip(saved["coarser"], reduced, strict=True)))
        return
    if not args.models:
        parser.error("name at least one model file")
    out = args.out or Path("scores") / f"{args.split}.json"
    if out.exists():
        raise SystemExit(f"{out} already holds scores. Print them with --show, or delete the file "
                         "to score again. The test tiles are meant to be scored once.")
    if not (args.data / "images" / args.split).exists():
        raise SystemExit(f"There are no {args.split} tiles in {args.data}. Get them with "
                         "python -m scripts.download_gamus_samples")
    names = [p.parent.name if p.stem == "model" else p.stem for p in args.models]
    if len(set(names)) < len(names):
        raise SystemExit(f"The model files need different names, not {names}")
    models = {name: HeightModel.load(path, args.device)
              for name, path in zip(names, args.models, strict=True)}
    scores, reduced = score(args.data, args.split, models, args.also_at)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split, "models": [str(p) for p in args.models],
                               "scores": {name: s.to_json() for name, s in scores.items()},
                               "coarser": {pixel: {name: s.to_json() for name, s in part.items()}
                                           for pixel, part in reduced.items()}}))
    show(args.split, scores, reduced)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
