"""
Turn GeoNRW (Germany, 1 m photos with laser heights and land classes, CC BY 4.0) into tiles.

    python -m scripts.fetch_geonrw --archive data/nrw_dataset.tar.gz --download    # 32 GB

GeoNRW gives heights above the sea. The ground below houses and trees is worked out from the open
ground around them. Where none is near, as deep inside a forest, the height stays unknown.
"""

import argparse
import multiprocessing
import shutil
import tarfile
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from scripts.download_gamus_samples import is_complete
from scripts.fetch_satellite import read_raster
from scripts.make_splits import spread
from scripts.scenes_to_tiles import write_tile

REPO = "torchgeo/geonrw"
REVISION = "e9a2500bd0b9e482fc09a83b8a60b326bc1dfc49"
PARTS = ("rgb.jp2", "dem.tif", "seg.tif")
VAL_CITIES = ("duesseldorf", "herne", "neuss")  # the test cities of GeoNRW's own authors

BACKGROUND, FOREST, WATER, FIELD, GRASS, ROAD, HOUSE = 0, 1, 2, 3, 5, 9, 10
OPEN = (WATER, FIELD, GRASS, ROAD)
CELL = 5  # metres. The ground is worked out in cells of this size
REACH = 10  # cells that the ground is carried into a place where it is hidden
STEEPEST, TOLERANCE = 0.4, 1.0  # what stands out more than this is a tree or a wall, not ground


def _cells(values: np.ndarray, percent: float) -> np.ndarray:
    """A percentile in each cell. NaN where fewer than a fifth of the pixels count."""
    rows, columns = (n // CELL for n in values.shape)
    blocks = values[:rows * CELL, :columns * CELL].reshape(rows, CELL, columns, CELL)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(rows, columns, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cells without any pixel
        found = np.nanpercentile(blocks, percent, axis=-1)
    found[np.isfinite(blocks).sum(-1) < CELL * CELL / 5] = np.nan
    return found


def _neighbours(cells: np.ndarray) -> np.ndarray:
    around = np.pad(cells, 1, constant_values=np.nan)
    return np.stack([around[1 + r:around.shape[0] - 1 + r, 1 + c:around.shape[1] - 1 + c]
                     for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)])


def _mean(stack: np.ndarray) -> np.ndarray:
    counts = np.isfinite(stack).sum(0)
    return np.where(counts, np.nansum(stack, 0) / np.maximum(counts, 1), np.nan)


def above_ground(surface: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Heights above ground in metres for 1 m pixels, NaN where the ground cannot be known."""
    surface = np.where(np.isfinite(surface) & (surface > -400), surface, np.nan)
    clear = np.isin(classes, OPEN)
    built = ~clear & ~np.isin(classes, (BACKGROUND, FOREST, HOUSE))  # yards, rails, squares
    ground = _cells(np.where(clear, surface, np.nan), 50)
    ground = np.where(np.isfinite(ground), ground, _cells(np.where(built, surface, np.nan), 20))

    # Crowns over a yard are not ground: they stand out from the lowest cells around them.
    reach, size = 5, ground.shape
    wide = np.pad(ground, reach, constant_values=np.nan)
    limit = np.full(size, np.inf)
    for r in range(-reach, reach + 1):
        for c in range(-reach, reach + 1):
            there = wide[reach + r:reach + r + size[0], reach + c:reach + c + size[1]]
            limit = np.fmin(limit, there + STEEPEST * CELL * np.hypot(r, c) + TOLERANCE)
    ground[ground > limit] = np.nan

    # Carry the ground into the gaps, then let it settle like a stretched skin, which keeps a
    # slope a slope.
    hidden = np.isnan(ground)
    for _ in range(REACH):
        ground = np.where(np.isnan(ground), _mean(_neighbours(ground)), ground)
    for _ in range(20 * REACH):
        ground = np.where(hidden & np.isfinite(ground), _mean(_neighbours(ground)), ground)

    known = torch.from_numpy(np.isfinite(ground))[None, None].float()
    level = float(np.nanmean(ground)) if known.any() else 0.0
    cells = torch.from_numpy(np.nan_to_num(ground - level))[None, None].float()
    options = {"size": surface.shape, "mode": "bilinear", "align_corners": False}
    share = F.interpolate(known, **options)
    floor = (F.interpolate(cells * known, **options) / share.clamp(min=1e-6))[0, 0].numpy() + level
    return np.where(share[0, 0].numpy() > 0.5, np.maximum(surface - floor, 0), np.nan)


def gamus_classes(classes: np.ndarray, above: np.ndarray) -> np.ndarray:
    """
    The numbers of GAMUS. GeoNRW calls a whole block of houses with its gardens "residential", so
    a tall pixel there may be anything. Only its flat ground is sure.
    """
    found = np.full(classes.shape, 255, np.uint8)
    found[~np.isin(classes, (BACKGROUND, FOREST, HOUSE)) & (above < 1)] = 1
    for old, new in ((FOREST, 6), (HOUSE, 3), (WATER, 4)):
        found[classes == old] = new
    found[(classes == ROAD) & (above < 1)] = 5
    return found


def tile_name(member: str) -> str:
    """'./aachen/280_5628_rgb.jp2' -> 'NRW_aachen-280-5628'"""
    city, file = member.split("/")[-2:]
    return f"NRW_{city}-" + "-".join(file.split("_")[:2])


def make_tile(folder: str, name: str, out: Path, split: str) -> None:
    """Turn the three files of one tile into a training tile and remove them."""
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    files = [Path(folder) / f"{name}_{part}" for part in PARTS]
    rgb, surface, classes = (read_raster(file.read_bytes()) for file in files)
    for file in files:
        file.unlink()
    above = above_ground(surface[0].astype(np.float64), classes[0])
    write_tile(out, split, name, rgb[:3].transpose(1, 2, 0), above,
               gamus_classes(classes[0], above), 1.0)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Turn GeoNRW into training tiles.")
    parser.add_argument("--archive", type=Path, default=Path("data/nrw_dataset.tar.gz"))
    parser.add_argument("--download", action="store_true", help="fetch the archive first, 32 GB")
    parser.add_argument("--out", type=Path, default=Path("data/training"))
    parser.add_argument("--train", type=int, default=2500, help="tiles, evenly spread")
    parser.add_argument("--val", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1,
                        help="processes that work out the heights while the archive is read")
    args = parser.parse_args(argv)
    if args.download and not args.archive.exists():
        from huggingface_hub import hf_hub_download

        args.archive.parent.mkdir(parents=True, exist_ok=True)
        Path(hf_hub_download(REPO, "nrw_dataset.tar.gz", repo_type="dataset", revision=REVISION,
                             local_dir=args.archive.parent)).rename(args.archive)
    if not args.archive.exists():
        raise SystemExit(f"{args.archive} is not there. Add --download to fetch it, 32 GB.")

    with tarfile.open(args.archive, "r|gz") as archive:
        names = sorted({tile_name(m.name) for m in archive if m.name.endswith(PARTS[0])})
    held_out = [n for n in names if n[len("NRW_"):].split("-")[0] in VAL_CITIES]
    split = dict.fromkeys(spread([n for n in names if n not in set(held_out)], args.train), "train")
    split |= dict.fromkeys(spread(held_out, args.val), "val")
    wanted = {name: part for name, part in split.items()
              if not is_complete(args.out / "images" / part / f"{name}_RGB.h5")}
    waiting, made, jobs = defaultdict(set), len(split) - len(wanted), []

    def count() -> None:
        nonlocal made
        made += 1
        if made % 100 == 0 or made == len(split):
            print(f"  {made}/{len(split)} tiles", flush=True)

    # The files of one tile lie far apart in the archive. They wait for each other on disk.
    with tempfile.TemporaryDirectory(dir=args.archive.parent) as folder, \
            ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool, \
            tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            kind = member.name.rsplit("_", 1)[-1]
            if kind not in PARTS or (name := tile_name(member.name)) not in wanted:
                continue
            with archive.extractfile(member) as file, open(f"{folder}/{name}_{kind}", "wb") as copy:
                shutil.copyfileobj(file, copy)
            waiting[name].add(kind)
            if len(waiting[name]) < len(PARTS):
                continue
            del waiting[name]
            job = folder, name, args.out, wanted[name]
            if args.workers > 1:
                jobs.append(pool.submit(make_tile, *job))
            else:
                make_tile(*job)
                count()
        for job in jobs:
            job.result()  # tells what went wrong, if anything did
            count()
    if waiting:
        print(f"  {len(waiting)} tiles are incomplete in the archive and were left out")


if __name__ == "__main__":
    main()
