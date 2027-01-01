"""
How good could our way of joining get if the network were perfect? The 12 Swiss validation scenes.

The true height above ground (laser surface minus laser ground) takes the place of the network.
What is left is the error of the elevation model that no network can take away by this way of
joining. No network runs here.     python ../experiments/scripts/limit_of_joining.py   (from code/)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.photo import read_photo
from src.terrain import absolute_heights, on_coarse_grid, on_photo_grid, read_elevation

sums = defaultdict(lambda: np.zeros(2))
for path in sorted(Path("data/scenes").glob("*/scene.json")):
    about = json.loads(path.read_text("utf-8"))
    if about["request"]["split"] != "val":
        continue
    kind, here = about["request"]["landscape"], path.parent
    photo, dem = read_photo(here / "photo.tif"), read_elevation(here / "dem.tif")
    level = about["height_system"]["egm2008_minus_national_predicted_m"]
    laser = on_photo_grid(read_elevation(here / "dsm.tif"), photo, fill=False) + level
    ground = on_photo_grid(read_elevation(here / "dtm.tif"), photo, fill=False) + level
    true = np.maximum(laser - ground, 0)
    filled = np.where(np.isfinite(true), true, 0)
    srtm = read_elevation(here / "srtm.tif", "egm96").counted_from("egm2008")
    alone = on_photo_grid(dem, photo)
    half = np.where(filled > 20, 20 + (filled - 20) * 0.0, filled)  # tall things cut at 20 m
    tries = {"elevation model alone": alone, "perfect network, our joining": absolute_heights(photo, filled, dem),
             "perfect below 20 m, nothing taller": absolute_heights(photo, half, dem),
             "perfect network on true ground": ground + filled}
    for name, guess in tries.items():
        for against, error in (("laser", guess - laser),
                               ("SRTM", on_coarse_grid(guess, photo, srtm) - srtm.heights)):
            e = error[np.isfinite(error)]
            for place in (kind, "all"):
                sums[name, against, place] += (np.square(e, dtype=np.float64).sum(), e.size)
places = ("all", "urban", "sparse", "hilly", "forest")
for against in ("laser", "SRTM"):
    print(f"\nRMSE against {against:6}" + " " * 20 + "".join(f"{p:>9}" for p in places))
    for name in dict.fromkeys(k[0] for k in sums):
        print(f"{name:39}" + "".join(
            f"{np.sqrt(sums[name, against, p][0] / sums[name, against, p][1]):9.2f}" for p in places))
