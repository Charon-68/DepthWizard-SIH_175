"""
Which height file scores best, depending on what it is compared with and how?

ISRO's statement names LiDAR, its answers name "absolute DSM such as SRTM or Copernicus". On the 12
Swiss validation scenes, from heights kept by join_cache.py. No network runs here.

    cd code && PYTHONPATH=. ../tools/python/bin/python ../experiments/scripts/reference_choice.py C10x
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.photo import read_photo
from src.terrain import on_coarse_grid, on_photo_grid, read_elevation, smooth

KEPT, NAME = Path("../experiments/cache"), sys.argv[1]


def balanced(surface, base, photo, dem, rounds=4):
    """Take away what the averages of the elevation model's cells would notice."""
    want = on_coarse_grid(base, photo, dem)
    for _ in range(rounds):
        off = np.nan_to_num(on_coarse_grid(surface, photo, dem) - want)
        surface = surface - on_photo_grid(replace(dem, heights=off.astype(np.float32)), photo)
    return surface


def scene(name):
    here = Path("data/scenes") / name
    photo, dem = read_photo(here / "photo.tif"), read_elevation(here / "dem.tif")
    level = json.loads((here / "scene.json").read_text())["height_system"]["egm2008_minus_national_predicted_m"]
    laser = on_photo_grid(read_elevation(here / "dsm.tif"), photo, fill=False) + level
    ground = on_photo_grid(read_elevation(here / "dtm.tif"), photo, fill=False) + level
    srtm = read_elevation(here / "srtm.tif", "egm96").counted_from("egm2008")
    told = np.load(KEPT / NAME / f"{name}.npz")
    h, base = np.where(told["valid"], told["h"].astype("f4"), np.nan), on_photo_grid(dem, photo)
    perfect = np.nan_to_num(np.maximum(laser - ground, 0))
    files = {"large shapes only": base}
    for share in (.25, .5, .75, 1):
        files[f"detail x {share}"] = base + share * (h - smooth(h, photo.pixel, 30))
    files["detail, cells kept equal"] = balanced(files["detail x 1"], base, photo, dem)
    files["perfect network"] = base + perfect - smooth(perfect, photo.pixel, 30)
    out = {}
    for way, surface in files.items():
        for against, true in (("laser", laser), ("SRTM", on_photo_grid(srtm, photo)), ("Copernicus", base)):
            out[way, against + " pixels"] = score(surface, true)
        for against, model in (("SRTM", srtm), ("Copernicus", dem)):
            out[way, against + " cells"] = score(on_coarse_grid(surface, photo, model), model.heights)
    return name, out


def score(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    e = (a[ok] - b[ok]).astype("f8")
    return np.sqrt((e ** 2).mean()), np.abs(e).mean(), np.corrcoef(a[ok], b[ok])[0, 1]


if __name__ == "__main__":
    names = sorted(p.stem for p in (KEPT / NAME).glob("ch_*.npz"))
    if len(names) != 12:
        raise SystemExit(f"{len(names)} of 12 scenes")
    with ProcessPoolExecutor(3) as pool:
        found = dict(pool.map(scene, names))
    ways, columns = (list(dict.fromkeys(k[i] for k in found[names[0]])) for i in (0, 1))
    table = {}
    for i, measure in enumerate(("RMSE", "MAE", "correlation")):
        print(f"\n{measure + ', mean of 12 scenes':28}" + "".join(f"{c:>19}" for c in columns))
        for way in ways:
            row = [float(np.mean([found[n][way, c][i] for n in names])) for c in columns]
            table[f"{measure}, {way}"] = dict(zip(columns, (round(v, 4) for v in row)))
            print(f"{way:28}" + "".join(f"{v:19.3f}" for v in row))
    Path(f"../experiments/scores/reference_choice_{NAME}.json").write_text(json.dumps(table, indent=1))
