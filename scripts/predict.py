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

from src.datum import DATUMS
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate, find_elevation, save, view
from src.terrain import read_elevation, read_points
from src.weights import find_model

CACHE = Path.home() / ".cache" / "depthwizard"


def show_download(done: int, size: int) -> None:
    share = f"{100 * done // size}%" if size else f"{done / 1e6:.0f} MB"
    print(f"\rDownloading the model (once): {share}", end="\n" if done == size else "", flush=True)


def main(argv=None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description="Heights and a 3D view from one overhead photo.")
    parser.add_argument("photo", type=Path, help="PNG, JPG, TIFF or GeoTIFF")
    parser.add_argument("--metres-per-pixel", type=float, help="for photos without coordinates")
    parser.add_argument("--bands", type=int, nargs=3, metavar=("RED", "GREEN", "BLUE"),
                        help="numbers of the colour bands in a TIFF that does not name them")
    parser.add_argument("--dem", default="copernicus", metavar="FILE",
                        help="elevation model as GeoTIFF, or 'none' for heights above ground")
    parser.add_argument("--dem-datum", choices=DATUMS,
                        help="what the heights of your --dem count from, if the file does not say")
    parser.add_argument("--datum", choices=DATUMS,
                        help="what the result shall count from: egm2008 (Copernicus), egm96 "
                             "(SRTM) or wgs84 (GPS). By default as the elevation model does")
    parser.add_argument("--no-detail", action="store_true",
                        help="keep only the shapes of the elevation model. Closer to other coarse "
                             "models such as SRTM, farther from real heights")
    parser.add_argument("--points", type=Path, metavar="CSV",
                        help="measured heights: x,y,height or lon,lat,height")
    parser.add_argument("--reference", type=Path, metavar="FILE",
                        help="better heights of the same place, to score the result")
    parser.add_argument("--reference-datum", choices=DATUMS,
                        help="what the heights of your --reference count from")
    parser.add_argument("--out", type=Path, help="folder for the results (outputs/<photo name>)")
    parser.add_argument("--model", type=Path, help="your own model file")
    parser.add_argument("--no-view", action="store_true", help="skip the 3D view")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    began = time.time()
    try:
        photo = read_photo(args.photo, args.metres_per_pixel, bands=args.bands)
        elevation = find_elevation(photo, args.dem, CACHE, args.dem_datum)
        points = read_points(args.points, photo) if args.points and photo.crs else args.points
        reference = read_elevation(args.reference, args.reference_datum, photo) if args.reference \
            else None
        model = HeightModel.load(find_model(args.model, show_download), args.device)
        result = estimate(photo, model, elevation, points, reference,
                          detail=not args.no_detail, datum=args.datum)
    except ValueError as error:  # every message for people in this project is one
        raise SystemExit(f"{error}") from error

    files = save(result, args.out or Path("outputs") / args.photo.stem)
    if not args.no_view:
        files["view"] = view(result, files["about"].with_name("view.html"), args.photo.name)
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
                  f"MAE {scores['MAE']:.2f} m, correlation {scores['correlation'] or 0:.3f}, "
                  f"RMSE without bias {scores['RMSE without bias']:.2f} m")
    for name, path in files.items():
        print(f"  {name.replace('_', ' ')}: {path}")
    return files


if __name__ == "__main__":
    main()
