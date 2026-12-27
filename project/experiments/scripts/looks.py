"""Does the network need natural colours? GAMUS validation tiles in grey, with swapped bands, darker, hazier.
   python looks.py MODEL  (every 3rd tile, about a minute alone)"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
model = HeightModel.load(Path(sys.argv[1]), pick_device())
tiles = GamusHeightDataset(Path("data/screen_ch"), crop_size=None, split="val")
looks = {"as it is": lambda x: x, "grey (panchromatic)": lambda x: x.mean(0, keepdim=True).expand(3, -1, -1), "blue and red swapped": lambda x: x.flip(0),
         "darker x0.7": lambda x: x * 0.7, "hazy": lambda x: x * 0.6 + 0.3, "false colour (red, green, dark)": lambda x: torch.stack([x[0], x[1], x[1] * 0.5])}
error = {k: {} for k in looks}
for i in range(0, len(tiles), 3):
    t = tiles[i]; place = t["sample_id"].split("_")[0]
    for name, change in looks.items():
        e = (model.heights(change(t["image"]).contiguous(), t["metres_per_pixel"]) - t["height"][0])[t["mask"][0]]
        error[name].setdefault(place, []).append(float((e ** 2).mean()))
places = sorted(error["as it is"])
print(f"{'RMSE in metres':34}" + "".join(f"{p:>8}" for p in ("all", *places)))
for name, by in error.items():
    print(f"{name:34}" + "".join(f"{np.sqrt(np.mean(v)):8.2f}" for v in (sum(by.values(), []), *(by[p] for p in places))))
