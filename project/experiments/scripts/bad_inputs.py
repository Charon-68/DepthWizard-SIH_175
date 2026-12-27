"""Run every photo of the bad-input audit through the new command and show what a person would see."""
import contextlib, io, json, sys, tempfile, time, traceback
from pathlib import Path
import os
sys.path.insert(0, os.getcwd())
import numpy as np, rasterio
from scripts import predict
keep = Path.home() / "Downloads/DepthWizard-SIH2026/experiments/bad_inputs"
skip = {"s4000x3000.jpg", "huge182MP.png"} if "--big" not in sys.argv else set()
for path in sorted([*(keep / "photos").glob("*"), *(keep / "bad").glob("*.jpg"), *(keep / "bad").glob("*.png")]):
    if path.name in skip or path.suffix in (".xml", ".npy", ".json"): continue
    if "--big" in sys.argv and path.name not in ("s4000x3000.jpg", "huge182MP.png"): continue
    out, began = io.StringIO(), time.time()
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(out):
        try:
            files = predict.main([str(path), "--dem", "none", "--no-view", "--model", os.environ.get("MODEL", "../models/S4/model.safetensors"), "--out", folder, "--device", os.environ.get("DEVICE", "mps")])
            with rasterio.open(files.get("above_ground") or files["relative"]) as f: h = f.read(1, masked=True)
            about = json.loads(files["about"].read_text())
            end = f"OK {h.shape} mean {h.mean():.1f} max {h.max():.1f} empty {np.ma.getmaskarray(h).mean():.0%} | {len(about['buildings']) and about['buildings']['listed'] if about.get('buildings') else 0} buildings | " + "; ".join(n[:70] for n in about["notes"] if "scale of the photo" not in n)
        except SystemExit as stop: end = f"STOP: {stop}"
        except BaseException as error: end = "TRACEBACK " + "".join(traceback.format_exception_only(error)).strip()[:200]
    print(f"{path.name:22} {time.time()-began:4.1f}s {end}"[:260], flush=True)
