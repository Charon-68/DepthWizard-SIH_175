"""
Can another way of joining get closer, if the network were perfect? Only a look, 12 Swiss validation scenes.

Elevation model minus the blurred network heights is a guess of the bare ground. Ground is smoother than
roofs, so that guess may be smoothed before the heights are put on it. No network runs here.
    python ../experiments/scripts/limit_of_joining_2.py   (from code/)
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.photo import read_photo
from src.terrain import on_photo_grid, read_elevation, smooth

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
    true = np.nan_to_num(np.maximum(laser - ground, 0))
    bare = on_photo_grid(dem, photo) - smooth(true, photo.pixel, 30)
    tries = {"as now": bare}
    for width in (30, 60, 120):
        tries[f"ground smoothed over {width} m"] = smooth(bare, photo.pixel, width)
    for name, guess in tries.items():
        e = guess + true - laser
        e = e[np.isfinite(e)]
        off = (guess - ground)[np.isfinite(guess - ground)]
        for place in (kind, "all"):
            sums[name, place] += (np.square(e, dtype=np.float64).sum(), e.size)
        sums[name + " BIAS", kind] += (off.sum(dtype=np.float64), off.size)
places = ("all", "urban", "sparse", "hilly", "forest")
print("RMSE against laser" + " " * 21 + "".join(f"{p:>9}" for p in places))
for name in dict.fromkeys(k[0] for k in sums if "BIAS" not in k[0]):
    print(f"{name:39}" + "".join(f"{np.sqrt(sums[name, p][0] / sums[name, p][1]):9.2f}" for p in places))
print("steady error of the ground, as now     " + " " * 9 + "".join(
    f"{sums['as now BIAS', p][0] / sums['as now BIAS', p][1]:+9.2f}" for p in places[1:]))
