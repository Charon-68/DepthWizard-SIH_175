"""How should the elevation model and the network's detail be joined? Swiss VALIDATION scenes only."""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
from src.terrain import on_coarse_grid, on_photo_grid, read_elevation, smooth
from rasterio.warp import reproject, Resampling
model = HeightModel.load(Path(sys.argv[1]), pick_device())
folders = [p.parent for p in sorted(Path("data/scenes").glob("*/scene.json")) if json.loads(p.read_text())["request"]["split"] == "val"]
rows = {}
def add(name, place, guess, truth):
    e = (guess - truth)[np.isfinite(guess) & np.isfinite(truth)]
    rows.setdefault(name, {}).setdefault(place, []).append((float((e ** 2).mean()), float(np.abs(e).mean())))
def matched(photo, base, above, dem, times=3):
    """Shift the detail until its average over every cell of the elevation model fits that cell."""
    out = base + above - smooth(above, photo.pixel, 30)
    for _ in range(times):
        gap = dem.heights - on_coarse_grid(out, photo, dem)
        gap = np.where(np.isfinite(gap), gap, 0).astype(np.float32)
        fine = np.zeros(out.shape, np.float32)
        reproject(gap, fine, src_transform=dem.transform, src_crs=dem.crs, dst_transform=photo.transform, dst_crs=photo.crs, resampling=Resampling.cubic_spline)
        out = out + fine
    return out
for f in folders:
    about = json.loads((f / "scene.json").read_text()); place = about["request"]["landscape"]
    photo, dem = read_photo(f / "photo.tif"), read_elevation(f / "dem.tif")
    laser = on_photo_grid(read_elevation(f / "dsm.tif"), photo) + about["height_system"]["egm2008_minus_national_predicted_m"]
    r = estimate(photo, model, dem); above, base = r.above_ground, r.coarse
    add("elevation model alone", place, base, laser)
    for width in (10, 15, 20, 30, 45, 60, 100):
        low = smooth(above, photo.pixel, width)
        for gain in (0.75, 1.0, 1.25, 1.5):
            add(f"blur {width:3d} m x {gain}", place, base + gain * (above - low), laser)
    add("matched cells", place, matched(photo, base, above, dem), laser)
places = sorted({p for r in rows.values() for p in r})
print(len(folders), "scenes; RMSE / mean error"); print(" " * 24 + "".join(f"{p:>16}" for p in ("all", *places)))
for name, r in rows.items():
    everything = [x for p in places for x in r[p]]
    print(f"{name:24}" + "".join(f"{np.sqrt(np.mean([a for a, _ in v])):9.2f} /{np.mean([b for _, b in v]):5.2f}" for v in (everything, *(r[p] for p in places))))
