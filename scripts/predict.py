"""
Heights and a 3D view from one overhead photo.

    python -m scripts.predict photo.tif                          # GeoTIFF: absolute heights
    python -m scripts.predict photo.jpg --metres-per-pixel 0.6   # metres above ground
    python -m scripts.predict photo.png                          # relative heights
    python -m scripts.predict photo.tif --dem srtm.tif --reference lidar.tif

A GeoTIFF needs a coarse elevation model for absolute heights. By default the free Copernicus
model is fetched for that place, once. Give your own file with --dem to work without internet.
"""

import argparse
import time
from pathlib import Path

import torch

from src.height_model import HeightModel
from src.metrics import pick_device
from src.photo import read_photo
from src.pipeline import estimate, save
from src.terrain import TerrainError, fetch_copernicus, read_elevation, read_points
from src.weights import find_model

CACHE = Path.home() / ".cache" / "depthwizard"


def show_download(done: int, size: int) -> None:
    share = f"{100 * done // size}%" if size else f"{done / 1e6:.0f} MB"
    print(f"\rDownloading the model (once): {share}", end="\n" if done == size else "", flush=True)


def main(argv=None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description="Heights and a 3D view from one overhead photo.")
    parser.add_argument("photo", type=Path, help="PNG, JPG, TIFF or GeoTIFF")
    parser.add_argument("--metres-per-pixel", type=float, help="for photos without coordinates")
    parser.add_argument("--dem", default="copernicus", metavar="FILE",
                        help="elevation model as GeoTIFF, or 'none' for heights above ground")
    parser.add_argument("--points", type=Path, metavar="CSV",
                        help="measured heights: x,y,height or lon,lat,height")
    parser.add_argument("--reference", type=Path, metavar="FILE",
                        help="better heights of the same place, to score the result")
    parser.add_argument("--out", type=Path, help="folder for the results (outputs/<photo name>)")
    parser.add_argument("--model", type=Path, help="your own model file")
    parser.add_argument("--no-view", action="store_true", help="skip the 3D view")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    began = time.time()
    try:
        photo = read_photo(args.photo, args.metres_per_pixel)
        elevation = None
        if args.dem not in ("none", "copernicus"):
            elevation = read_elevation(args.dem)
        elif args.dem == "copernicus" and photo.crs:
            try:
                elevation = fetch_copernicus(photo, CACHE)
            except TerrainError as error:
                photo.notes.append(f"{error}. These are heights above ground, not absolute")
        points = read_points(args.points, photo) if args.points and photo.crs else args.points
        reference = read_elevation(args.reference) if args.reference else None
        model = HeightModel.load(find_model(args.model, show_download), args.device)
        result = estimate(photo, model, elevation, points, reference)
    except ValueError as error:  # every message for people in this project is one
        raise SystemExit(f"{error}") from error

    files = save(result, args.out or Path("outputs") / args.photo.stem)
    if not args.no_view:
        from src.viewer import view_result  # the 3D view is a large file, so only on demand

        files["view"] = view_result(result, files["about"].with_name("view.html"),
                                    args.photo.name)
    above = f"metres above {result.datum}" if result.surface is not None else \
        {"relative": "relative, scale unknown", "above ground": "metres above ground"}[result.kind]
    print(f"{args.photo.name}: {photo.rgb.shape[1]} x {photo.rgb.shape[0]} pixels, "
          f"heights in {above}, {time.time() - began:.1f} s")
    for note in result.notes:
        print(f"  note: {note}")
    for name, scores in (("this result", result.scores),
                         ("elevation model alone", result.baseline)):
        if scores and scores["RMSE"] is not None:
            print(f"  against the reference, {name}: RMSE {scores['RMSE']:.2f} m, "
                  f"MAE {scores['MAE']:.2f} m, correlation {scores['correlation'] or 0:.3f}")
    for name, path in files.items():
        print(f"  {name.replace('_', ' ')}: {path}")
    return files


if __name__ == "__main__":
    main()
