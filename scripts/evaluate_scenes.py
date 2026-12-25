"""
Score absolute heights on open laser scenes with towns, fields, hills and forests.

    python -m scripts.evaluate_scenes --split val runs/v2/model.safetensors
    python -m scripts.evaluate_scenes --show scores/scenes_val.json

Three questions, never mixed:

  against laser                 is it right? The laser surface is the truth.
  above ground                  are buildings and trees as tall as the laser says?
  against the elevation model   does it agree with Copernicus? That model is also our input, so
                                this shows consistency, not accuracy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
from src.scores import HEIGHTS, TileScores, compare
from src.terrain import on_coarse_grid, on_photo_grid, read_elevation

ALONE = "elevation model alone"
LASER, ABOVE, AGREE = "against laser", "above ground", "against the elevation model"


def score(folders: list[Path], models: dict[str, HeightModel]) -> dict[str, dict[str, TileScores]]:
    scores = {LASER: {n: TileScores() for n in (ALONE, *models)},
              ABOVE: {n: TileScores() for n in models},
              AGREE: {n: TileScores() for n in models}}

    def add(question, name, guess, truth):
        both = np.isfinite(guess) & np.isfinite(truth)
        scores[question][name].add(tile, np.where(both, guess, 0), np.where(both, truth, 0), both)

    for i, folder in enumerate(folders):
        about = json.loads((folder / "scene.json").read_text())
        tile = f"{about['request']['landscape']}_{about['request']['name']}"
        photo, elevation = read_photo(folder / "photo.tif"), read_elevation(folder / "dem.tif")
        laser, ground = (on_photo_grid(read_elevation(folder / name), photo)
                         for name in ("dsm.tif", "dtm.tif"))
        # National heights and Copernicus count from slightly different sea levels.
        level = about["height_system"]["egm2008_minus_national_predicted_m"]
        for name, model in models.items():
            result = estimate(photo, model, elevation)
            add(LASER, name, result.surface, laser + level)
            add(ABOVE, name, result.above_ground, np.maximum(laser - ground, 0))
            add(AGREE, name, on_coarse_grid(result.surface, photo, elevation), elevation.heights)
        add(LASER, ALONE, result.coarse, laser + level)
        print(f"\r{i + 1}/{len(folders)} scenes", end="", flush=True)
    print("\r", end="")
    return scores


def show(split: str, scores: dict[str, dict[str, TileScores]]) -> None:
    first = scores[LASER][ALONE]
    places = (None, *first.places())
    print(f"{split}: {len(first.tiles)} scenes. RMSE / mean error / correlation, in metres.")
    for question, by_name in scores.items():
        print(f"\n{question + (' (consistency, not accuracy)' if question == AGREE else ''):34}"
              + "".join(f"{place or 'all scenes':>22}" for place in places))
        for name, result in by_name.items():
            cells = [result.summary(place)["all"] for place in places]
            print(f"{name:34}" + "".join(
                f"{c['RMSE']:>10.2f} /{c['MAE']:5.2f} /{c['correlation'] or 0:5.2f}"
                for c in cells))
    print("\nsteady error by true height above ground (below zero: guessed too low)")
    for name, result in scores[ABOVE].items():
        values = result.summary()
        print(f"{name:34}" + ", ".join(f"{group}: {values[group]['bias']:+.1f}"
                                       for group in HEIGHTS if values[group]["pixels"]))
    names = list(scores[LASER])
    for old in dict.fromkeys((ALONE, names[-2])):
        print(f"\n{names[-1]} against {old}, laser: change in RMSE (below zero is better)")
        for place in places:
            change = compare(scores[LASER][old], scores[LASER][names[-1]], "RMSE", place=place)
            print(f"  {place or 'all scenes':12}{change['difference']:+.2f}"
                  f"  ({change['low']:+.2f} to {change['high']:+.2f})")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score absolute heights on laser scenes.")
    parser.add_argument("models", type=Path, nargs="*", help="model files, the oldest first")
    parser.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--out", type=Path, help="file for the scores (scores/scenes_<split>.json)")
    parser.add_argument("--show", type=Path, metavar="FILE", help="print saved scores and stop")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if args.show:
        saved = json.loads(args.show.read_text())
        show(saved.pop("split"), {question: {n: TileScores.from_json(s) for n, s in part.items()}
                                  for question, part in saved.items()})
        return
    if not args.models:
        parser.error("name at least one model file")
    out = args.out or Path("scores") / f"scenes_{args.split}.json"
    if out.exists():
        raise SystemExit(f"{out} already holds scores. Print them with --show, or delete the file "
                         "to score again. The test scenes are meant to be scored once.")
    folders = [path.parent for path in sorted(args.scenes.glob("*/scene.json"))
               if json.loads(path.read_text())["request"]["split"] == args.split]
    if not folders:
        raise SystemExit(f"There are no {args.split} scenes in {args.scenes}. Get them with "
                         "python -m scripts.fetch_scenes")
    models = {p.parent.name if p.stem == "model" else p.stem: HeightModel.load(p, args.device)
              for p in args.models}
    scores = score(folders, models)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split} | {
        question: {name: s.to_json() for name, s in part.items()}
        for question, part in scores.items()}))
    show(args.split, scores)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
