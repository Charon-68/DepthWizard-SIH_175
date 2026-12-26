"""
Score absolute heights on the Indian scenes, once, after every choice has been made.

    python -m scripts.evaluate_india runs/v2/model.safetensors
    python -m scripts.evaluate_india --show

The reference is a surface computed from satellite stereo photos, not laser (see docs/DATA.md):

  - Laser points of one satellite pass put it about 4 m too high. "Without bias" takes one steady
    difference out: that of the scene in a scene's row, a single one for all scenes in the first.
  - It was fitted to other elevation models, so at the scale of hills it is not independent of
    Copernicus, which is our input.
  - The photo does not lie exactly on it. Three questions keep that apart:

  against stereo                the files as they are published
  against stereo, photo moved   the same after moving the photo by the shift that fetch_india
                                measured between photo and surface, without any height of ours
  against SRTM                  averages of 30 m cells. SRTM is not our input

Our heights are averaged to the 2 m cells of the reference. The plain elevation model is scored in
the same way beside every model.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from rasterio.transform import Affine

from scripts.evaluate_scenes import ALONE, SRTM
from src.height_model import HeightModel, pick_device
from src.photo import Photo, read_photo
from src.pipeline import estimate
from src.scores import TileScores
from src.terrain import on_coarse_grid, read_elevation

STEREO, MOVED = "against stereo", "against stereo, photo moved"
SAVED = Path("scores/india.json")


def moved(photo: Photo, about: dict) -> Photo:
    """The photo shifted sideways onto the reference."""
    shift = about["quality"]["alignment"]
    step = Affine.translation(shift["dsm_east_of_photo_m"], shift["dsm_north_of_photo_m"])
    return replace(photo, transform=step @ photo.transform)


def score(folders: list[Path], models: dict[str, HeightModel]) -> dict[str, dict[str, TileScores]]:
    scores = {question: {n: TileScores() for n in (ALONE, *models)}
              for question in (STEREO, MOVED, SRTM)}

    def add(question, name, heights, photo, truth):
        guess = on_coarse_grid(heights, photo, truth)
        both = np.isfinite(guess) & np.isfinite(truth.heights)
        scores[question][name].add(scene, np.where(both, guess, 0),
                                   np.where(both, truth.heights, 0), both)

    for i, folder in enumerate(folders):
        about = json.loads((folder / "scene.json").read_text("utf-8"))
        scene = about["request"]["name"].replace("_", " ")  # one place per scene for TileScores
        photo, elevation = (read_photo(folder / "photo.tif"),
                            read_elevation(folder / "dem.tif", "egm2008"))
        stereo = read_elevation(folder / "dsm.tif", "wgs84").counted_from("egm2008")
        srtm = read_elevation(folder / "srtm.tif", "egm96").counted_from("egm2008")
        for question, picture in ((STEREO, photo), (MOVED, moved(photo, about))):
            for name, model in models.items():
                result = estimate(picture, model, elevation)
                add(question, name, result.surface, picture, stereo)
                if question == STEREO:
                    add(SRTM, name, result.surface, picture, srtm)
            add(question, ALONE, result.coarse, picture, stereo)
            if question == STEREO:
                add(SRTM, ALONE, result.coarse, picture, srtm)
        print(f"\r{i + 1}/{len(folders)} scenes", end="", flush=True)
    print("\r", end="")
    return scores


def without_bias(values: dict) -> float:
    return max(0, values["RMSE"] ** 2 - values["bias"] ** 2) ** 0.5


def show(scores: dict[str, dict[str, TileScores]]) -> None:
    places = scores[STEREO][ALONE].places()
    print(f"India: {len(places)} scenes, a stereo surface as reference, not laser. Metres")
    for question, by_name in scores.items():
        print(f"\n{question:28}{'':24}{'RMSE':>8}{'mean error':>12}{'bias':>8}"
              f"{'RMSE without bias':>19}{'correlation':>13}")
        for place in (None, *places):
            for name, result in by_name.items():
                values = result.summary(place)["all"]
                if not values["pixels"]:
                    continue
                # A pool of scenes at different heights always correlates, so average the scenes.
                print(f"{place or 'all scenes':28}{name:24}{values['RMSE']:8.2f}"
                      f"{values['MAE']:12.2f}{values['bias']:+8.2f}{without_bias(values):19.2f}"
                      f"{result.within('correlation', place) or 0:13.4f}")
    print(f"\n{len(places)} scenes of one valley are too few for a range of uncertainty.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score absolute heights on the Indian scenes.")
    parser.add_argument("models", type=Path, nargs="*", help="model files, the oldest first")
    parser.add_argument("--scenes", type=Path, default=Path("data/scenes_in"))
    parser.add_argument("--out", type=Path, default=SAVED, help=f"file for the scores ({SAVED})")
    parser.add_argument("--show", type=Path, metavar="FILE", nargs="?", const=SAVED,
                        help=f"print saved scores and stop ({SAVED})")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    if args.show:
        if not args.show.exists():
            raise SystemExit(f"{args.show} does not exist: nothing has been scored yet")
        show({question: {n: TileScores.from_json(s) for n, s in part.items()}
              for question, part in json.loads(args.show.read_text("utf-8"))["scores"].items()})
        return
    if not args.models:
        parser.error("name at least one model file")
    if args.out.exists():
        raise SystemExit(f"{args.out} already holds scores. Print them with --show. These scenes "
                         "are meant to be scored once.")
    folders = sorted(path.parent for path in args.scenes.glob("*/scene.json"))
    if not folders:
        raise SystemExit(f"There are no Indian scenes in {args.scenes}. Get them with "
                         "python -m scripts.fetch_india")
    models = {p.parent.name if p.stem == "model" else p.stem: HeightModel.load(p, args.device)
              for p in args.models}
    if len(models) < len(args.models) or ALONE in models:
        parser.error("two models have the same name. Rename one of the files")
    scores = score(folders, models)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"scenes": [folder.name for folder in folders], "scores": {
        question: {name: s.to_json() for name, s in part.items()}
        for question, part in scores.items()}}))
    show(scores)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
