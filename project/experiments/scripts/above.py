"""Keep a model's heights above ground for the validation scenes, so that comparisons need no network.
   python above.py MODEL OUT_FOLDER"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = HeightModel.load(Path(sys.argv[1]), pick_device())
for p in sorted(Path("data/scenes").glob("*/scene.json")):
    if json.loads(p.read_text())["request"]["split"] == "val" and not (out / f"{p.parent.name}.npy").exists():
        np.save(out / f"{p.parent.name}.npy", estimate(read_photo(p.parent / "photo.tif"), model).above_ground.astype(np.float32))
        print(p.parent.name, flush=True)
