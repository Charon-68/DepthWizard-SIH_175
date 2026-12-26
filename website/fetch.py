"""
Fetch the sharp photos of the scenes on the website, and what belongs to them.

    python -m website.fetch [name ...]

website/scenes.json says which places. For each one ../data/showcase/<name>/ gets
    sharp.tif      the photo with pixels of 0.25 m, only for looking at
    photo.tif      the same with 0.5 m, which is what the network sees
    dem.tif        Copernicus GLO-30 around it
    reference.tif  laser heights, only for the Swiss scenes
None of these places was used for training, and none belongs to the final test.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds

from scripts.fetch_scenes import GDAL, SWISS, with_file
from src.photo import read_photo
from src.pipeline import find_elevation

HERE = Path(__file__).parent
SCENES = json.loads((HERE / "scenes.json").read_text("utf-8"))
OUT = HERE.parents[1] / "data" / "showcase"
FINE, SEEN = 0.25, 0.5  # metres per pixel


def write(path: Path, layers: np.ndarray, crs, transform, **more) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=layers.shape[0],
        height=layers.shape[1],
        width=layers.shape[2],
        dtype=layers.dtype,
        crs=crs,
        transform=transform,
        compress="deflate",
        **more,
    ) as file:
        file.write(layers)


def halves(photo: np.ndarray) -> np.ndarray:
    """Every 2 x 2 pixels averaged into one."""
    bands, rows, columns = photo.shape
    parts = photo.reshape(bands, rows // 2, 2, columns // 2, 2).astype(np.float32)
    return (parts.mean((2, 4)) + 0.5).astype(np.uint8)


def fetch(name: str, scene: dict) -> None:
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    size, crs = scene["size_m"], scene["crs"]
    left, top = scene["left"], scene["top"]
    count = round(size / FINE)
    grid = from_origin(left, top, FINE, FINE)
    address = scene["photo"].replace("SWISS", SWISS)

    def read(file):
        with WarpedVRT(
            file, crs=crs, transform=grid, width=count, height=count, resampling=Resampling.average
        ) as warped:
            return warped.read([1, 2, 3])

    if not (folder / "sharp.tif").exists():
        with rasterio.Env(**GDAL):
            sharp = with_file("/vsicurl/" + address, {}, read)
        write(folder / "sharp.tif", sharp, crs, grid)
    with rasterio.open(folder / "sharp.tif") as file:
        sharp = file.read()
    print(name, sharp.shape, f"empty {(sharp.max(0) == 0).mean():.2%}")
    write(folder / "photo.tif", halves(sharp), crs, from_origin(left, top, SEEN, SEEN))
    if "laser" in scene:
        source = HERE.parents[1] / "data/scenes" / scene["laser"]
        shutil.copy(source / "dem.tif", folder / "dem.tif")
        # Swiss heights count from another zero level. scene.json says by how much.
        about = json.loads((source / "scene.json").read_text("utf-8"))["height_system"]
        with rasterio.open(source / "dsm.tif") as file:
            window = from_bounds(left, top - size, left + size, top, file.transform)
            heights = file.read(window=window, masked=True).astype(np.float32).filled(np.nan)
            write(
                folder / "reference.tif",
                heights + about["egm2008_minus_national_predicted_m"],
                file.crs,
                file.window_transform(window),
                nodata=np.nan,
            )
        return
    photo = read_photo(folder / "photo.tif")
    dem = find_elevation(photo, "copernicus", Path.home() / ".cache/depthwizard")
    if dem is None:
        raise SystemExit(f"{name}: {photo.notes[-1]}. Run it again")
    write(
        folder / "dem.tif",
        np.nan_to_num(dem.heights, nan=-9999)[None].astype(np.float32),
        dem.crs,
        dem.transform,
        nodata=-9999,
    )


if __name__ == "__main__":
    for wanted in sys.argv[1:] or [n for n, s in SCENES.items() if "photo" in s]:
        fetch(wanted, SCENES[wanted])
