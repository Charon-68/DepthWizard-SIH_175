"""
Does a network that learned from buildings only now lift the streets and trees between them too?

The photos have no heights there, so the mean height given by two networks is compared.
    python ../final/experiments/scripts/delhi_outside.py DATA SPLIT OLD NEW     (from code/)
"""
import json
import sys
from pathlib import Path

import torch

from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device

data, split, *paths = sys.argv[1:]
tiles = GamusHeightDataset(Path(data), crop_size=None, split=split)
means = {path: [] for path in paths}
pixels = []
for path in paths:
    model = HeightModel.load(Path(path), pick_device())
    for i in range(len(tiles)):
        tile = tiles[i]
        # 5 m and more from the inside of every building
        near = torch.nn.functional.max_pool2d(tile["mask"].float()[None], 21, 1, 10)[0, 0] > 0
        heights = model.heights(tile["image"], tile["metres_per_pixel"])
        means[path].append(float(heights[~near].sum()))
        if path == paths[0]:
            pixels.append(int((~near).sum()))
result = {path: sum(total) / sum(pixels) for path, total in means.items()}
print(json.dumps({"pixels": sum(pixels), "mean height outside buildings, m": result}, indent=1))
