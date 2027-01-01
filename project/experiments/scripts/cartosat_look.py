"""
Heights above ground on the pieces of ISRO's Cartosat-2S photos. There is no true height, so this is a look and no score.

    PYTHONPATH=. python ../experiments/scripts/cartosat_look.py PARTS OUT MODEL [MODEL ...]      (from code/)

Each place is read as the program reads it (pan, colour, sharp) and with each colour stretched by itself (balanced).
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image

from src.height_model import HeightModel, pick_device
from src.photo import read_photo

parts, out, models = Path(sys.argv[1]), Path(sys.argv[2]), [Path(m) for m in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
TOP = 20  # metres, white in the pictures


def balanced(path):
    with rasterio.open(path) as file:
        bands = file.read().astype("float32")
    low, high = (np.percentile(bands, q, axis=(1, 2), keepdims=True) for q in (0.5, 99.5))
    return ((bands - low) / (high - low) * 255).clip(0, 255).round().astype("uint8").transpose(1, 2, 0)


photos = {}
for path in sorted(parts.glob("[a-z]*.tif")):  # not the hidden files of a Mac
    place, kind = path.stem.rsplit("_", 1)
    photo = read_photo(path)
    photos[place, kind] = photo.rgb, sum(photo.pixel) / 2
    if kind == "sharp":
        photos[place, "balanced"] = balanced(path), sum(photo.pixel) / 2
result, maps = {}, {}
for path in models:
    model, name = HeightModel.load(path, pick_device()), path.parent.name
    for (place, kind), (rgb, pixel) in photos.items():
        heights = model.heights(torch.from_numpy(rgb.copy()).permute(2, 0, 1), pixel).cpu().float()
        heights = torch.nn.functional.interpolate(heights[None, None], (1000, 1000), mode="area")[0, 0].numpy()
        maps[name, place, kind] = heights
        result[f"{name} {place} {kind}"] = {"mean": float(heights.mean()), "above 2.5 m": float((heights > 2.5).mean()),
                                            **{f"p{q}": float(np.percentile(heights, q)) for q in (50, 90, 99)}}
for (name, place, kind), heights in maps.items():
    other = maps[name, place, "balanced"]
    result[f"{name} {place} {kind}"]["agreement with balanced"] = float(np.corrcoef(heights.ravel(), other.ravel())[0, 1])
    print(f"{name:6}{place:12}{kind:9}", " ".join(f"{k} {v:.2f}" for k, v in result[f"{name} {place} {kind}"].items()))
for place in sorted({key[0] for key in photos}):
    rows = [np.hstack([np.asarray(Image.fromarray(photos[place, kind][0]).resize((700, 700))) for kind in ("pan", "colour", "sharp", "balanced")])]
    for path in models:
        row = np.hstack([maps[path.parent.name, place, kind] for kind in ("pan", "colour", "sharp", "balanced")])
        grey = Image.fromarray((row / TOP * 255).clip(0, 255).astype("uint8")).resize((2800, 700))
        rows.append(np.repeat(np.asarray(grey)[..., None], 3, 2))
    Image.fromarray(np.vstack(rows)).save(out / f"{place}.jpg", quality=85)
(out / "cartosat.json").write_text(json.dumps(result, indent=1))
print("CARTOSAT FINISHED")
