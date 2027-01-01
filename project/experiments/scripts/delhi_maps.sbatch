#!/bin/bash
#SBATCH --job-name=dw-maps
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Height maps of version 2.0 and D3 for the 36 open validation photos of New Delhi, to look at.
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
python - <<'P'
from pathlib import Path
import numpy as np
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
tiles = GamusHeightDataset(Path("../data/dfc2023/delhi_open"), crop_size=None, split="val")
kept = {}
for name, path in (("v2", "../final/models/final/model.safetensors"), ("D3", "../runs/D3/model.safetensors")):
    model = HeightModel.load(Path(path), pick_device())
    for i in range(len(tiles)):
        t = tiles[i]
        kept[f"{name} {t['sample_id']}"] = model.heights(t["image"], t["metres_per_pixel"]).numpy().astype(np.float16)
np.savez_compressed("../final/delhi_maps.npz", **kept)
P
echo "ended $?"; echo MAPS FINISHED
