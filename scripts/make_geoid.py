"""Rebuild src/geoid.tif, the small table of sea level that src/datum.py reads.

    python -m scripts.make_geoid                     # downloads 83 MB to data/geoid, once

The two official grids come from the PROJ content server, https://cdn.proj.org. They are made from
work by the US National Geospatial-Intelligence Agency and are in the public domain
(https://cdn.proj.org/us_nga_README.txt). The file holds, in whole centimetres:

    page 1   the whole world every 15 arc-minutes, band 1 EGM2008 and band 2 EGM96
    page 2   India and its neighbours every 5 arc-minutes, EGM2008 only

EGM96 has no finer page because it holds no finer detail. At the end the command compares the
result with the full EGM2008 grid and prints the errors.
"""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import rasterio

from src import datum

SERVER = "https://cdn.proj.org"
GRIDS = {  # name and SHA-256
    "us_nga_egm08_25.tif": "4191d471eefebf24091b56dbc604353cb3b8cf8cc70e448bb9ae56a272bef17a",
    "us_nga_egm96_15.tif": "db493027562c9b004d7220fa881f5603adada4e1c5029b933fa7de4547b0e78d",
}
INDIA = (64, 4, 100, 40)  # west, south, east, north. Wide enough for all of the Himalaya
CENTIMETRE = 0.01


def fetch(name: str, folder: Path) -> Path:
    """Download one grid unless it is there, and check that it is the expected file."""
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".part")
        with urllib.request.urlopen(f"{SERVER}/{name}", timeout=60) as answer:
            with open(unfinished, "wb") as file:
                shutil.copyfileobj(answer, file)
        unfinished.replace(path)
    with open(path, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != GRIDS[name]:
            raise SystemExit(f"{path} is not the file this was made for. Delete it and try again")
    return path


def write(path: Path, egm2008: np.ndarray, egm96: np.ndarray) -> None:
    """`egm2008` every 2.5 and `egm96` every 15 arc-minutes, from 90 north and 180 west."""
    west, south, east, north = INDIA
    rows = slice((90 - north) * 24, (90 - south) * 24 + 1, 2)
    columns = slice((180 + west) * 24, (180 + east) * 24 + 1, 2)
    pages = [(np.stack([egm2008[::6, ::6], egm96]), ("EGM2008", "EGM96"), -180, 90, 1 / 4),
             (egm2008[None, rows, columns], ("EGM2008",), west, north, 1 / 12)]
    for page, (heights, names, left, top, step) in enumerate(pages):
        place = rasterio.Affine(step, 0, left - step / 2, 0, -step, top + step / 2)
        with rasterio.open(path, "w", driver="GTiff", count=len(names), height=heights.shape[1],
                           width=heights.shape[2], dtype="int16", crs="EPSG:4326", transform=place,
                           compress="deflate", predictor=2, zlevel=9, tiled=True,
                           interleave="band",
                           APPEND_SUBDATASET="YES" if page else "NO") as file:
            file.write(np.round(heights / CENTIMETRE).astype(np.int16))
            file.scales, file.units = (CENTIMETRE,) * len(names), ("metre",) * len(names)
            for band, name in enumerate(names, 1):
                file.set_band_description(band, f"{name} geoid above the WGS 84 ellipsoid")
            file.update_tags(TIFFTAG_COPYRIGHT="Derived from work by NGA. Public Domain",
                             source=f"{SERVER}: {', '.join(GRIDS)}")


def measure(egm2008: np.ndarray) -> None:
    """Print how far src/datum.py is from the full grid, at every point of that grid."""
    for name, (west, south, east, north) in (("India and neighbours", (68, 6, 98, 38)),
                                             ("the world", (-180, -90, 180, 90))):
        lon = np.arange(west * 24, min(east * 24 + 1, 180 * 24)) / 24
        worst, squares, count = 0.0, 0.0, 0
        for row in range((90 - north) * 24, (90 - south) * 24 + 1, 60):
            truth = egm2008[row:min(row + 60, (90 - south) * 24 + 1)]
            truth = truth[:, (180 + west) * 24:][:, :len(lon)]
            lat = 90 - (row + np.arange(len(truth))[:, None]) / 24
            error = datum.geoid("egm2008", lon, lat) - truth
            worst = max(worst, np.abs(error).max())
            squares, count = squares + (error ** 2).sum(), count + error.size
        print(f"EGM2008, {name}: largest error {worst:.2f} m, RMS {(squares / count) ** 0.5:.3f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--downloads", type=Path, default=Path("data/geoid"),
                        help="folder for the two official grids")
    parser.add_argument("--output", type=Path, default=datum.FILE)
    options = parser.parse_args()
    grids = []
    for name in GRIDS:
        with rasterio.open(fetch(name, options.downloads)) as file:
            grids.append(file.read(1))
    write(options.output, *grids)
    print(f"{options.output}: {options.output.stat().st_size / 1e6:.2f} MB")
    if options.output.resolve() == datum.FILE.resolve():
        measure(grids[0])


if __name__ == "__main__":
    main()
