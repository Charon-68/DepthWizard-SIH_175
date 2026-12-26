"""
Score surfaces against single laser points measured from space, for places without a laser map.

    python -m scripts.evaluate_laser_points --photos data/kerala/open --points data/kerala/open \\
        --out scores/kerala_open.json v1 S4 final
    python -m scripts.evaluate_laser_points --show scores/kerala_open.json

--photos is a folder of GeoTIFF photos named <place>_<number>.tif, --points one of answers of
OpenAltimetry (ATL03, JSON). The elevation model alone is Copernicus and is scored beside every
model. src/laser_points.py says which points are used. The laser alone decides what is "ground" and
what is "raised".
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from scripts.evaluate_scenes import ALONE
from src.height_model import HeightModel, pick_device
from src.laser_points import pieces, read_beams, sample
from src.photo import Photo, read_photo
from src.pipeline import estimate
from src.scores import TileScores, compare
from src.terrain import Elevation, fetch_copernicus

KINDS = ("all", "ground", "raised")
CACHE = Path.home() / ".cache/depthwizard"


def score(photos: list[Path], points: list[Path], models: dict[str, HeightModel],
          terrain: Callable[[Photo], Elevation]) -> dict[str, dict[str, TileScores]]:
    scores = {kind: {name: TileScores() for name in (ALONE, *models)} for kind in KINDS}
    beams = [beam for path in points for beam in read_beams(path)]
    for i, path in enumerate(photos):
        photo = read_photo(path)
        found = pieces(beams, photo)
        if found:
            elevation = terrain(photo)
            results = {name: estimate(photo, model, elevation) for name, model in models.items()}
            guesses = {name: sample(result.surface, found) for name, result in results.items()}
            guesses[ALONE] = sample(next(iter(results.values())).coarse, found)
            laser = np.array([piece.height for piece in found])
            raised = np.array([piece.raised for piece in found])
            known = np.isfinite(sum(guesses.values()))
            for kind, keep in zip(KINDS, (known, known & ~raised, known & raised), strict=True):
                for name, guess in guesses.items():
                    scores[kind][name].add(path.stem, guess, laser, keep)
        print(f"\r{i + 1}/{len(photos)} photos", end="", flush=True)
    print("\r", end="")
    return scores


def show(scores: dict[str, dict[str, TileScores]]) -> None:
    for kind, by_name in scores.items():
        first = by_name[ALONE]
        count = first.summary()["all"]["pixels"]
        print(f"\n{kind}: {count} pieces of 10 m in {len(first.tiles)} photos")
        if not count:
            continue
        for name, result in by_name.items():
            values = result.summary()["all"]
            print(f"  {name:24} RMSE {values['RMSE']:5.2f}  MAE {values['MAE']:5.2f}  "
                  f"steady error {values['bias']:+5.2f} m", end="")
            if name != ALONE:
                change = compare(first, result, "RMSE")
                print(f"   against the elevation model {change['difference']:+.2f} "
                      f"({change['low']:+.2f} to {change['high']:+.2f})", end="")
            print()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score surfaces against laser points from space.")
    parser.add_argument("models", type=Path, nargs="*", help="model files, the oldest first")
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--points", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--show", type=Path, metavar="FILE", help="print saved scores and stop")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if args.show:
        show({kind: {name: TileScores.from_json(s) for name, s in part.items()}
              for kind, part in json.loads(args.show.read_text("utf-8")).items()})
        return
    if not (args.models and args.photos and args.points and args.out):
        parser.error("--photos, --points, --out and at least one model are needed")
    if args.out.exists():
        raise SystemExit(f"{args.out} already holds scores. Print them with --show")
    photos, points = sorted(args.photos.glob("*.tif")), sorted(args.points.glob("*.json"))
    if not (photos and points):
        raise SystemExit("There are no photos (*.tif) or no laser points (*.json) there")
    models = {p.parent.name if p.stem == "model" else p.stem: HeightModel.load(p, args.device)
              for p in args.models}
    scores = score(photos, points, models, lambda photo: fetch_copernicus(photo, CACHE))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({kind: {name: s.to_json() for name, s in part.items()}
                                    for kind, part in scores.items()}))
    show(scores)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
