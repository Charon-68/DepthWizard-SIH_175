"""
How far do tall buildings lean in the Hong Kong photos? For every laser sheet: move the roofs by lean x height until their edges
lie on edges of the photo. Run from ~/depthwizard on Prajna:   python hongkong_lean.py T11-NW-D [SHEET ...]

lean = metres to the east and north that a roof is moved, per metre of height. The score is the mean strength of the photo's
edges under the moved roof edges, divided by that without lean.
"""
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

tile = Path("raw/hongkong") / sys.argv[1]
STEPS = np.arange(-0.4, 0.401, 0.04)


def inside(path):
    return next(n for n in zipfile.ZipFile(path).namelist() if n.lower().endswith(".tif"))


def one(sheet):
    layers = {}
    for kind in ("dsm", "dtm"):
        path = tile / kind / f"{sheet}.zip"
        with rasterio.open(f"zip://{path}!{inside(path)}") as file:
            layers[kind], box = file.read(1), file.bounds
    with rasterio.open(f"zip://{tile}/photo.zip!{inside(tile / 'photo.zip')}") as file:
        photo = file.read(out_shape=(3, *layers["dsm"].shape), window=from_bounds(*box, file.transform), boundless=True,
                          resampling=Resampling.average).mean(0)
    above = layers["dsm"] - layers["dtm"]
    down, across = np.gradient(photo)
    strength = np.hypot(down, across)
    strength = np.minimum(strength, np.percentile(strength, 98))
    high = above > 30
    rim = high & ~(np.roll(high, 2, 0) & np.roll(high, -2, 0) & np.roll(high, 2, 1) & np.roll(high, -2, 1))
    row, column = np.nonzero(rim)
    if len(row) < 1500:
        return sheet, None
    tall = above[row, column]
    best = {}
    for east in STEPS:
        for north in STEPS:
            r, c = (row - north * tall / 0.5).round().astype(int), (column + east * tall / 0.5).round().astype(int)
            good = (r >= 0) & (r < above.shape[0]) & (c >= 0) & (c < above.shape[1])
            best[east, north] = strength[r[good], c[good]].mean()
    (east, north), top = max(best.items(), key=lambda item: item[1])
    middle = min(best, key=lambda k: abs(k[0]) + abs(k[1]))
    return sheet, (round(east, 2), round(north, 2), top / best[middle], len(row), float(np.percentile(tall, 95)),
                   (box.left + box.right) / 2, (box.bottom + box.top) / 2)


if __name__ == "__main__":
    sheets = sys.argv[2:] or sorted(p.stem for p in (tile / "dsm").glob("*.zip") if zipfile.is_zipfile(p) and zipfile.is_zipfile(tile / "dtm" / p.name))
    with ProcessPoolExecutor(6) as pool:
        for sheet, found in pool.map(one, sheets):
            print(sheet, "too few tall roofs" if found is None else "lean east %+.2f north %+.2f  edges x%.2f  %d rim pixels, tall ones %.0f m, at %.0f %.0f" % found, flush=True)
