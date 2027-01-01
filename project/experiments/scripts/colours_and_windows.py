"""
Two weaknesses seen on ISRO's Cartosat photos, measured against laser on the 12 Swiss validation scenes.

colours   the photo as it is; turned into raw satellite numbers (each colour with the range it has in the Cartosat-2S photo of
          Bhubaneswar) and read back with one stretch for all colours, as the program does; and with one stretch for each colour
windows   how many network pixels are seen at once, and how many of them neighbours share

    PYTHONPATH=. python ../experiments/scripts/colours_and_windows.py SCENES OUT MODEL [MODEL ...]      (from code/)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.scores import TileScores, compare
from src.terrain import on_photo_grid, read_elevation

RAW = np.array([[143, 516], [223, 518], [166, 315]], "float32")  # red, green, blue: 1st and 99th percentile of the whole photo
WINDOWS = {"518/126": (518, 126), "518/259": (518, 259), "770/252": (770, 252), "1036/252": (1036, 252)}


def stretch(raw, each):
    axis = (0, 1) if each else None
    low, high = (np.percentile(raw, q, axis=axis, keepdims=True) for q in (0.5, 99.5))
    return ((raw - low) / (high - low) * 255).clip(0, 255).round().astype("uint8")


folders = sorted(p.parent for p in Path(sys.argv[1]).glob("*/scene.json") if json.loads(p.read_text())["request"]["split"] == "val")
print(len(folders), "scenes")
scores = {}
for path in sys.argv[3:]:
    model, name = HeightModel.load(Path(path), pick_device()), Path(path).parent.name
    for folder in folders:
        photo = read_photo(folder / "photo.tif")
        laser, ground = (on_photo_grid(read_elevation(folder / f"{k}.tif"), photo, fill=False) for k in ("dsm", "dtm"))
        truth = np.maximum(laser - ground, 0)
        raw = (RAW[:, 0] + photo.rgb / 255 * (RAW[:, 1] - RAW[:, 0])).round()
        ways = {"as it is": (photo.rgb, "518/126"), "one stretch for all": (stretch(raw, False), "518/126"),
                "one stretch for each": (stretch(raw, True), "518/126"),
                **{f"window {w}": (photo.rgb, w) for w in WINDOWS if w != "518/126"}}
        for way, (rgb, window) in ways.items():
            guess = model.heights(torch.from_numpy(rgb.copy()).permute(2, 0, 1), photo.pixel, *WINDOWS[window]).cpu()
            known = torch.from_numpy(np.isfinite(truth) & photo.valid)
            place = json.loads((folder / "scene.json").read_text())["request"]["landscape"]
            scores.setdefault((name, way), TileScores()).add(f"{place}_{folder.name}", guess,
                                                            torch.from_numpy(np.nan_to_num(truth)).float(), known)
        print(name, folder.name, flush=True)
out = {f"{name}: {way}": result.to_json() for (name, way), result in scores.items()}
Path(sys.argv[2]).write_text(json.dumps(out))
for (name, way), result in scores.items():
    cells = [f"{place} {result.summary(place)['all']['RMSE']:.2f}" for place in result.places()]
    base = scores[name, "one stretch for all" if way == "one stretch for each" else "as it is"]
    change = compare(base, result, "RMSE")
    print(f"{name:6}{way:22} all {result.summary()['all']['RMSE']:.2f}  {'  '.join(cells)}   change {change['difference']:+.2f} "
          f"({change['low']:+.2f} to {change['high']:+.2f})   steady {result.summary()['all']['bias']:+.2f}")
print("COLOURS FINISHED")
