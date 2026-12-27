"""
How much of the average height of buildings and trees does Copernicus already contain?

    python ../experiments/scripts/share.py truth            # laser only, Swiss training scenes
    python ../experiments/scripts/share.py model MODEL OUT  # Swiss validation scenes

Now:    surface = Copernicus + h - blur(h)
Tried:  surface = Copernicus + h - share * blur(h)
"""
import json
import sys
from pathlib import Path

import numpy as np

from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
from src.scores import TileScores, compare
from src.terrain import on_photo_grid, read_elevation, smooth

SHARES = (0, .25, .5, .6, .7, .8, .9, 1, 1.1)


def scenes(split):
    for path in sorted(Path("data/scenes").glob("*/scene.json")):
        about = json.loads(path.read_text())
        if about["request"]["split"] == split and path.parent.name.startswith("ch_"):
            yield path.parent, about


def load(folder, about):
    photo, dem = read_photo(folder / "photo.tif"), read_elevation(folder / "dem.tif")
    laser, bare = (on_photo_grid(read_elevation(folder / n), photo, fill=False) for n in ("dsm.tif", "dtm.tif"))
    level = about["height_system"]["egm2008_minus_national_predicted_m"]
    return photo, dem, laser + level, bare + level


def truth():
    found = {}
    for folder, about in scenes("train"):
        if "_more_" in folder.name:
            continue
        photo, dem, laser, bare = load(folder, about)
        h = np.where(np.isfinite(laser - bare), np.maximum(laser - bare, 0), np.nan)
        wide, base = smooth(h, photo.pixel, 30), on_photo_grid(dem, photo)
        ok = np.isfinite(h) & np.isfinite(base)
        step = np.zeros_like(ok); step[::20, ::20] = True; ok &= step
        x, y = wide[ok], smooth(np.where(np.isfinite(h), base - bare, np.nan), photo.pixel, 30)[ok]
        share, start = np.polyfit(x, y, 1)
        kind = about["request"]["landscape"]
        found.setdefault(kind, []).append((folder.name, share, start, x.mean(), y.mean(), x, y))
    for kind, rows in found.items():
        x, y = (np.concatenate([r[i] for r in rows]) for i in (5, 6))
        slope, start = np.polyfit(x, y, 1)
        print(f"{kind:8}{len(rows):3} scenes: Copernicus above the ground = {slope:.2f} x average height {start:+.2f} m;"
              f"  middle scene {np.median([r[1] for r in rows]):.2f}; averages {x.mean():.2f} m and {y.mean():.2f} m", flush=True)


def model(path, out):
    network = HeightModel.load(Path(path), pick_device())
    scores = {s: TileScores() for s in SHARES}
    low = {s: [] for s in SHARES}
    for folder, about in scenes("val"):
        photo, dem, laser, bare = load(folder, about)
        result = estimate(photo, network, dem)
        h, base = result.above_ground, on_photo_grid(dem, photo)
        wide = smooth(np.where(photo.valid, h, np.nan), photo.pixel, 30)
        name = f"{about['request']['landscape']}_{about['request']['name']}"
        flat = np.isfinite(laser) & (laser - bare < .5)
        for s in SHARES:
            guess = base + h - s * wide
            both = np.isfinite(guess) & np.isfinite(laser)
            scores[s].add(name, np.where(both, guess, 0), np.where(both, laser, 0), both)
            low[s].append(np.nanmean((guess - laser)[flat]))
        print(name, flush=True)
    for s in SHARES:
        change = compare(scores[1], scores[s], "RMSE")
        cells = [scores[s].summary(p)["all"] for p in (None, *scores[s].places())]
        print(f"share {s:4}: " + "  ".join(f"{p or 'all'} {c['RMSE']:.2f}/{c['MAE']:.2f}" for p, c in zip((None, *scores[s].places()), cells))
              + f"   open ground {np.mean(low[s]):+.2f} m   against 1: {change['difference']:+.2f} ({change['low']:+.2f} to {change['high']:+.2f})")
    Path(out).write_text(json.dumps({str(s): v.to_json() for s, v in scores.items()}))


truth() if sys.argv[1] == "truth" else model(*sys.argv[2:])
