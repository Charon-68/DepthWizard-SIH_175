"""
Score absolute heights on open laser scenes with towns, fields, hills and forests.

    python -m scripts.evaluate_scenes --split val runs/v2/model.safetensors
    python -m scripts.evaluate_scenes --show scores/scenes_val.json
    python -m scripts.evaluate_scenes --also-at 1 2.5 5 10 runs/v2/model.safetensors

Four questions, never mixed:

  against laser                 is it right? The laser surface is the truth.
  above ground                  are buildings and trees as tall as the laser says?
  against SRTM                  does it agree with another coarse model? Averages of 30 m cells, in
                                which single buildings do not show. SRTM is not our input.
  against the elevation model   does it agree with Copernicus? That model is also our input, so
                                this shows consistency, not accuracy.

--also-at repeats the first question with photos reduced to larger pixels. A reduced photo is only a
stand-in for a satellite that really has such pixels.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

from src.height_model import HeightModel, pick_device
from src.photo import Photo, read_photo
from src.pipeline import estimate
from src.scores import HEIGHTS, TileScores, compare
from src.terrain import on_coarse_grid, on_photo_grid, read_elevation

ALONE = "elevation model alone"
LASER, ABOVE = "against laser", "above ground"
SRTM, AGREE = "against SRTM", "against the elevation model"


def reduced(photo: Photo, metres: float) -> Photo:
    """The same place with larger pixels, each the average of what it covers."""
    shape = [max(1, int(n * p / metres + 1e-6)) for n, p in zip(photo.valid.shape, photo.pixel,
                                                                strict=True)]
    grid = photo.transform @ Affine.scale(metres / photo.pixel[1], metres / photo.pixel[0])
    rgb = np.zeros((3, *shape), np.uint8)
    reproject(photo.rgb.transpose(2, 0, 1), rgb, src_transform=photo.transform, src_crs=photo.crs,
              dst_transform=grid, dst_crs=photo.crs, resampling=Resampling.average)
    return Photo(rgb.transpose(1, 2, 0), np.ones(shape, bool), (metres, metres), photo.crs, grid)


def score(folders: list[Path], models: dict[str, HeightModel],
          coarser=()) -> dict[str, dict[str, TileScores]]:
    at = {metres: f"{LASER}, photo at {metres:g} m" for metres in coarser}
    scores = {question: {n: TileScores() for n in (ALONE, *models)}
              for question in (LASER, SRTM, *at.values())}
    scores |= {question: {n: TileScores() for n in models} for question in (ABOVE, AGREE)}

    def add(question, name, guess, truth):
        both = np.isfinite(guess) & np.isfinite(truth)
        scores[question][name].add(tile, np.where(both, guess, 0), np.where(both, truth, 0), both)

    for i, folder in enumerate(folders):
        about = json.loads((folder / "scene.json").read_text("utf-8"))
        tile = f"{about['request']['landscape']}_{about['request']['name']}"
        photo, elevation = read_photo(folder / "photo.tif"), read_elevation(folder / "dem.tif")
        surface, bare = (read_elevation(folder / name) for name in ("dsm.tif", "dtm.tif"))
        laser, ground = (on_photo_grid(layer, photo, fill=False) for layer in (surface, bare))
        srtm = read_elevation(folder / "srtm.tif", "egm96").counted_from("egm2008")
        # National heights and Copernicus count from slightly different sea levels.
        level = about["height_system"]["egm2008_minus_national_predicted_m"]
        for name, model in models.items():
            result = estimate(photo, model, elevation)
            add(LASER, name, result.surface, laser + level)
            add(ABOVE, name, result.above_ground, np.maximum(laser - ground, 0))
            add(SRTM, name, on_coarse_grid(result.surface, photo, srtm), srtm.heights)
            add(AGREE, name, on_coarse_grid(result.surface, photo, elevation), elevation.heights)
        add(LASER, ALONE, result.coarse, laser + level)
        add(SRTM, ALONE, on_coarse_grid(result.coarse, photo, srtm), srtm.heights)
        for metres, question in at.items():
            small = reduced(photo, metres)
            truth = on_photo_grid(surface, small, fill=False) + level
            for name, model in models.items():
                result = estimate(small, model, elevation)
                add(question, name, result.surface, truth)
            add(question, ALONE, result.coarse, truth)
        print(f"\r{i + 1}/{len(folders)} scenes", end="", flush=True)
    print("\r", end="")
    return scores


def show(split: str, scores: dict[str, dict[str, TileScores]]) -> None:
    first = scores[LASER][ALONE]
    places = (None, *first.places())
    print(f"{split}: {len(first.tiles)} scenes. RMSE / mean error in metres / correlation (the "
          "average of the scenes)")
    for question, by_name in scores.items():
        remark = " (consistency, not accuracy)" if question == AGREE else \
            " (resampled)" if "photo at" in question else ""
        print(f"\n{question + remark:34}"
              + "".join(f"{place or 'all scenes':>22}" for place in places))
        for name, result in by_name.items():
            cells = [(result.summary(place)["all"], result.within("correlation", place))
                     for place in places]
            print(f"{name:34}" + "".join(f"{c['RMSE']:>10.2f} /{c['MAE']:5.2f} /{within or 0:5.2f}"
                                         for c, within in cells))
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
    parser.add_argument("--also-at", type=float, nargs="*", default=[], metavar="METRES",
                        help="score again with photos reduced to these pixel sizes")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if args.show:
        saved = json.loads(args.show.read_text("utf-8"))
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
               if json.loads(path.read_text("utf-8"))["request"]["split"] == args.split]
    if any(not (folder / "srtm.tif").exists() for folder in folders):
        raise SystemExit("Some scenes have no SRTM heights yet. Get them with "
                         "python -m scripts.fetch_scenes")
    if not folders:
        raise SystemExit(f"There are no {args.split} scenes in {args.scenes}. Get them with "
                         "python -m scripts.fetch_scenes")
    models = {p.parent.name if p.stem == "model" else p.stem: HeightModel.load(p, args.device)
              for p in args.models}
    scores = score(folders, models, args.also_at)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"split": args.split} | {
        question: {name: s.to_json() for name, s in part.items()}
        for question, part in scores.items()}))
    show(args.split, scores)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
