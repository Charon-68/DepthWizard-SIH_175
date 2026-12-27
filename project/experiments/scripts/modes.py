"""Three ways to add detail, against laser and against SRTM compared in three ways. VALIDATION scenes only.
   python modes.py FOLDER_FROM_ABOVE"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from rasterio.warp import reproject, Resampling
from src.photo import read_photo
from src.terrain import on_coarse_grid, on_photo_grid, read_elevation, smooth

def matched(photo, base, above, dem, times=3):
    out = base + above - smooth(above, photo.pixel, 30)
    for _ in range(times):
        gap = dem.heights - on_coarse_grid(out, photo, dem)
        gap = np.where(np.isfinite(gap), gap, 0).astype(np.float32)
        fine = np.zeros(out.shape, np.float32)
        reproject(gap, fine, src_transform=dem.transform, src_crs=dem.crs, dst_transform=photo.transform, dst_crs=photo.crs, resampling=Resampling.cubic_spline)
        out = out + fine
    return out

def at_centres(heights, photo, dem):
    cells = np.full(dem.heights.shape, np.nan, np.float32)
    reproject(heights, cells, src_transform=photo.transform, src_crs=photo.crs, dst_transform=dem.transform, dst_crs=dem.crs, resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    return cells

def one(folder):
    f = Path(folder); about = json.loads((f / "scene.json").read_text())
    photo, dem, srtm = read_photo(f / "photo.tif"), read_elevation(f / "dem.tif"), read_elevation(f / "srtm.tif")
    above = np.load(Path(sys.argv[1]) / f"{f.name}.npy")
    base = on_photo_grid(dem, photo)
    laser = on_photo_grid(read_elevation(f / "dsm.tif"), photo) + about["height_system"]["egm2008_minus_national_predicted_m"]
    fine = on_photo_grid(srtm, photo)
    ways = {"elevation model alone": base, "full detail": base + above - smooth(above, photo.pixel, 30), "cells matched": matched(photo, base, above, dem)}
    result = {}
    for name, h in ways.items():
        for question, (a, b) in {"laser": (h, laser), "SRTM, our cell average": (on_coarse_grid(h, photo, srtm), srtm.heights),
                                 "SRTM, our pixel at the centre": (at_centres(h, photo, srtm), srtm.heights), "SRTM enlarged to our pixels": (h, fine)}.items():
            e = (a - b)[np.isfinite(a) & np.isfinite(b)]; ok = np.isfinite(a) & np.isfinite(b)
            result[question, name] = (float((e ** 2).mean()), float(np.abs(e).mean()), float(np.corrcoef(a[ok], b[ok])[0, 1]))
    return about["request"]["landscape"], result

if __name__ == "__main__":
    folders = [str(p.parent) for p in sorted(Path("data/scenes").glob("*/scene.json")) if json.loads(p.read_text())["request"]["split"] == "val"]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, folders))
    places = sorted({p for p, _ in rows})
    print(f"{len(rows)} scenes. RMSE / mean error / correlation (mean over scenes)\n" + " " * 56 + "".join(f"{p:>20}" for p in ("all", *places)))
    for key in rows[0][1]:
        cells = ""
        for place in (None, *places):
            v = [r[key] for p, r in rows if place in (None, p)]
            cells += f"{np.sqrt(np.mean([x[0] for x in v])):8.2f}/{np.mean([x[1] for x in v]):5.2f}/{np.mean([x[2] for x in v]):.3f}"
        print(f"{key[0]:32}{key[1]:24}" + cells)
