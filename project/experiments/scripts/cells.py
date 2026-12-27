"""Validation scenes only. (a) How to enlarge the 30 m model; (b) what to add to finer elevation models."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from rasterio.warp import reproject, Resampling
import rasterio
from src.photo import read_photo
from src.terrain import read_elevation, smooth
def grid(h, t, crs, photo, how):
    out = np.full(photo.valid.shape, np.nan, np.float32)
    reproject(h, out, src_transform=t, src_crs=crs, dst_transform=photo.transform, dst_crs=photo.crs, src_nodata=np.nan, dst_nodata=np.nan, resampling=how); return out
rows = {}
def add(k, e): rows.setdefault(k, []).append(float(np.nanmean(e ** 2)))
def one(f):
    about = json.loads((f / "scene.json").read_text()); photo = read_photo(f / "photo.tif"); above = np.load(Path(sys.argv[1]) / f"{f.name}.npy")
    dem, dsm = read_elevation(f / "dem.tif"), read_elevation(f / "dsm.tif"); laser = dsm.heights + about["height_system"]["egm2008_minus_national_predicted_m"]
    low = smooth(above, photo.pixel, 30)
    for name in ("cubic_spline", "bilinear", "cubic", "lanczos"):
        base = grid(dem.heights, dem.transform, dem.crs, photo, Resampling[name]); add(f"30 m model, {name}: alone", base - laser); add(f"30 m model, {name}: + detail", base + above - low - laser)
    for cell in (2, 5, 10, 20):
        n = int(round(cell / photo.pixel[0])); h, w = (s // n * n for s in laser.shape)
        coarse = laser[:h, :w].reshape(h // n, n, w // n, n).mean((1, 3)); t = photo.transform @ rasterio.Affine.scale(n)
        base = grid(coarse, t, photo.crs, photo, Resampling.cubic); add(f"{cell:2d} m model: alone", base - laser)
        for width in sorted({cell / 2, cell, 2 * cell, 30}): add(f"{cell:2d} m model: + detail finer than {width:g} m", base + above - smooth(above, photo.pixel, width) - laser)
fs = [p.parent for p in sorted(Path("data/scenes").glob("*/scene.json")) if json.loads(p.read_text())["request"]["split"] == "val"]
with ThreadPoolExecutor(2) as pool: list(pool.map(one, fs))
for k, v in rows.items(): print(f"{k:48}{np.sqrt(np.mean(v)):7.3f}")
