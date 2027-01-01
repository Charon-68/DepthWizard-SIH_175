"""
Turn a district of Hong Kong into training tiles: one for each laser sheet of 750 x 600 m.

    python -m scripts.hongkong_to_tiles raw/hongkong/T11-NW-D --out data/hongkong

A district is a folder with photo.zip and with dsm/SHEET.zip and dtm/SHEET.zip for every sheet,
each with one GeoTIFF. Height above ground is the laser surface minus the laser ground.
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from scripts.scenes_to_tiles import write_tile


def inside(path: Path) -> str:
    """Where rasterio finds the one GeoTIFF in a zip."""
    with zipfile.ZipFile(path) as file:
        names = [n for n in file.namelist() if n.lower().endswith((".tif", ".tiff"))]
    if len(names) != 1:
        raise SystemExit(f"{path} has {len(names)} GeoTIFFs, not one")
    return f"zip://{path}!{names[0]}"


def read_sheet(district: Path, sheet: str) -> tuple:
    """The height above ground, NaN where it was not measured, its grid and its borders."""
    layers, grids = [], []
    for kind in ("dsm", "dtm"):
        path = district / kind / f"{sheet}.zip"
        if not path.exists():
            what = {"dsm": "surface", "dtm": "ground"}[kind]
            raise SystemExit(f"{sheet}: the laser {what} is missing ({path})")
        with rasterio.open(inside(path)) as file:
            layers.append(file.read(1, masked=True).filled(np.nan))
            grids.append((file.transform, file.shape, file.crs))
            pixel, box = file.res[0], file.bounds
    if grids[0] != grids[1]:
        raise SystemExit(f"{sheet}: surface and ground are not on the same grid")
    return np.maximum(layers[0] - layers[1], 0), pixel, box


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Turn a Hong Kong district into tiles.")
    parser.add_argument("district", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/hongkong"))
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--leave-out", nargs="*", default=[], metavar="SHEET",
                        help="sheets that are not used, for example since their towers lean")
    args = parser.parse_args(argv)
    found = {path.stem for kind in ("dsm", "dtm") for path in (args.district / kind).glob("*.zip")}
    sheets = sorted(found - set(args.leave_out))
    with rasterio.open(inside(args.district / "photo.zip")) as photo:
        for sheet in sheets:
            above, pixel, box = read_sheet(args.district, sheet)
            window = from_bounds(*box, photo.transform)
            rows, columns = window.toranges()
            if min(rows[0], columns[0]) < -0.5 or rows[1] > photo.height + 0.5 \
                    or columns[1] > photo.width + 0.5:
                raise SystemExit(f"{sheet} is not inside the photo")
            rgb = photo.read([1, 2, 3], window=window, out_shape=(3, *above.shape),
                             resampling=Resampling.average).transpose(1, 2, 0)
            write_tile(args.out, args.split, f"HK_{sheet}", rgb, above,
                       np.full(above.shape, 255), pixel)
            print(f"{sheet}: {np.isfinite(above).mean():.0%} measured, "
                  f"highest {np.nanmax(above, initial=0):.0f} m", flush=True)
    print(f"{len(sheets)} sheets became tiles in {args.out}")


if __name__ == "__main__":
    main()
