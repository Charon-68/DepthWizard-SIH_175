"""
Turn laser scenes into tiles like those of GAMUS, so that the network can learn from both.

    python -m scripts.scenes_to_tiles --scenes data/scenes --out data/gamus_v2

Height above ground is the laser surface minus the laser ground. Each tile carries its own pixel
size. Scenes of the final test are never converted.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import rasterio

UNMEASURED = -5.0  # the mark that GAMUS uses


def write_layer(path: Path, data: np.ndarray, pixel: float, lean=None) -> None:
    """`lean`: see photo_lean in src/gamus_dataset.py. Leave it out if it is not known."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".part")
    with h5py.File(unfinished, "w") as file:
        layer = file.create_dataset("image", data=data, compression="gzip", compression_opts=4,
                                    shuffle=True, chunks=tuple(min(n, 256) for n in data.shape))
        layer.attrs["metres_per_pixel"] = pixel
        if lean is not None:
            layer.attrs["lean"] = lean
    unfinished.replace(path)


def write_tile(out: Path, split: str, name: str, rgb, above, classes, pixel, lean=None) -> None:
    """
    One tile as GAMUS has them. `above` is the height above ground, NaN where it is not known.
    The photo comes last: a tile whose photo is there is complete.
    """
    heights = np.where(np.isfinite(above), above, UNMEASURED).astype(np.float32)
    write_layer(out / "heights" / split / f"{name}_AGL.h5", heights, pixel)
    write_layer(out / "classes" / split / f"{name}_CLS.h5", classes.astype(np.uint8), pixel)
    write_layer(out / "images" / split / f"{name}_RGB.h5", rgb, pixel, lean)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Turn laser scenes into training tiles.")
    parser.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    parser.add_argument("--out", type=Path, default=Path("data/gamus_v2"))
    args = parser.parse_args(argv)
    made = 0
    for path in sorted(args.scenes.glob("*/scene.json")):
        scene = json.loads(path.read_text("utf-8"))["request"]
        if scene["split"] == "test":
            continue
        name = "CH_" + scene["name"].removeprefix("ch_")
        with rasterio.open(path.parent / "photo.tif") as file:
            rgb, pixel, grid = file.read([1, 2, 3]).transpose(1, 2, 0), file.res[0], file.transform
        heights = []
        for layer in ("dsm.tif", "dtm.tif"):
            with rasterio.open(path.parent / layer) as file:
                if file.transform != grid:
                    raise SystemExit(f"{path.parent / layer} is not on the grid of its photo")
                heights.append(file.read(1, masked=True).filled(np.nan))
        write_tile(args.out, scene["split"], name, rgb, np.maximum(heights[0] - heights[1], 0),
                   np.full(rgb.shape[:2], 255), pixel)
        made += 1
    print(f"{made} scenes became tiles in {args.out}")


if __name__ == "__main__":
    main()
