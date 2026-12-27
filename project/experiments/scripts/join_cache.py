"""
Let a network look once at each open place and keep what it says, to try ways of joining quickly.

    python ../experiments/scripts/join_cache.py MODEL NAME swiss imphal kerala [--grey] [--pixel 2.5]

Open places only: the 12 Swiss validation scenes, Imphal and the 40 open Kerala squares.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
from scripts.evaluate_scenes import reduced
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.terrain import fetch_copernicus, on_photo_grid, read_elevation
from website.export import Listener, colours

KEPT = Path("../experiments/cache")


def places(which):
    if which == "swiss":
        for path in sorted(Path("data/scenes").glob("ch_*/scene.json")):
            about = json.loads(path.read_text())
            if about["request"]["split"] == "val":
                yield path.parent.name, path.parent / "photo.tif", about
    elif which == "imphal":
        yield "imphal", Path("data/imphal_laser/photo/imphal_all.tif"), None
    else:
        for path in sorted(Path("data/kerala/open_light").glob("*.tif")):
            yield "kerala_" + path.stem, path, None


parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("name")
parser.add_argument("which", nargs="+")
parser.add_argument("--grey", action="store_true")
parser.add_argument("--pixel", type=float)
parser.add_argument("--flips", action="store_true")
args = parser.parse_args()
model = HeightModel.load(args.model, pick_device())
knows_kinds = None
for which in args.which:
    for name, path, about in places(which):
        photo = read_photo(path)
        if args.pixel:
            photo = reduced(photo, args.pixel)
        world = KEPT / (f"world_{args.pixel}" if args.pixel else "world") / f"{name}.npz"
        if not world.exists():
            world.parent.mkdir(parents=True, exist_ok=True)
            if about:
                level = about["height_system"]["egm2008_minus_national_predicted_m"]
                folder = path.parent
                laser, bare = (on_photo_grid(read_elevation(folder / n), photo, fill=False) + level
                               for n in ("dsm.tif", "dtm.tif"))
                base = on_photo_grid(read_elevation(folder / "dem.tif"), photo)
                np.savez(world, base=base, laser=laser.astype("f4"), bare=bare.astype("f4"))
            else:
                base = on_photo_grid(fetch_copernicus(photo, Path.home() / ".cache/depthwizard"), photo)
                np.savez(world, base=base)
        out = KEPT / args.name / f"{name}.npz"
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        rgb = photo.rgb
        if args.grey:
            rgb = np.repeat((rgb @ np.array([.299, .587, .114])).round().astype("u1")[..., None], 3, 2)
        if not photo.valid.all():
            rgb = np.where(photo.valid[..., None], rgb, rgb[photo.valid].mean(0).astype("u1"))
        listener = Listener(model)
        found = model.look(torch.from_numpy(rgb.copy()).permute(2, 0, 1), photo.pixel, flips=args.flips)
        model.network.everything = listener.asked  # or every place adds a listener that keeps everything
        more = {}
        if listener.windows and listener.windows[0][1] is not None and not args.flips:
            _, kinds, _ = colours(listener, listener.places(photo.valid.shape, photo.pixel), photo.valid.shape)
            more["kinds"] = (kinds * 255).round().astype("u1")
        np.savez(out, h=found["height"].numpy().astype("f2"), valid=photo.valid, **more)
        print(name, {k: v.shape for k, v in more.items()}, flush=True)
