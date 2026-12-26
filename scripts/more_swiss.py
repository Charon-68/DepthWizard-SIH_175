"""
Choose more Swiss training scenes at random places: fields, forests, villages and mountains.

    python -m scripts.more_swiss --count 300 --out splits/scenes_ch_more.json
    python -m scripts.fetch_scenes --list splits/scenes_ch_more.json       # 11 MB each

No scene lies within 3 km of a validation scene. Photo and laser survey are at most two years
apart, because a house built in between would teach something wrong.
"""

import argparse
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from rasterio.warp import transform

from scripts.fetch_scenes import SWISS, SWISS_SETS

KNOWN = Path("splits/scenes_ch.json")
WEST, EAST, SOUTH, NORTH = 2485, 2834, 1075, 1296  # km, Swiss grid
DISTANCE = 3000  # metres
YEARS_APART = 2
FILES = {"photo": "swissimage-dop10_{}_{}_0.1_2056.tif",
         "dsm": "swisssurface3d-raster_{}_{}_0.5_2056_5728.tif",
         "dtm": "swissalti3d_{}_{}_0.5_2056_5728.tif"}


def places(count: int, seed: int, keep_out: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Centres of squares of one kilometre, in random order. Many lie outside Switzerland."""
    rng = np.random.default_rng(seed)
    squares = rng.permutation((EAST - WEST) * (NORTH - SOUTH))
    chosen = []
    for square in squares:
        x = (WEST + int(square) % (EAST - WEST)) * 1000 + 500
        y = (SOUTH + int(square) // (EAST - WEST)) * 1000 + 500
        if all(max(abs(x - a), abs(y - b)) >= DISTANCE for a, b in keep_out):
            chosen.append((x, y))
        if len(chosen) == count:
            break
    return chosen


def closest_years(years: dict[str, list[int]]) -> dict[str, int] | None:
    pairs = [(abs(photo - dsm), -photo, photo, dsm)
             for photo in years["photo"] for dsm in years["dsm"]]
    if not pairs or not years["dtm"] or min(pairs)[0] > YEARS_APART:
        return None
    _, _, photo, dsm = min(pairs)
    return {"photo": photo, "dsm": dsm, "dtm": min(years["dtm"], key=lambda y: (abs(y - dsm), -y))}


def years_at(x: int, y: int) -> dict[str, list[int]]:
    """The years for which swisstopo has each layer of the square around x, y."""
    (east,), (north,) = transform("EPSG:2056", "EPSG:4326", [x], [y])
    square, found = f"{x // 1000}-{y // 1000}", {}
    for kind, name in SWISS_SETS.items():
        box = f"{east:.6f},{north:.6f},{east + 1e-5:.6f},{north + 1e-5:.6f}"
        with urllib.request.urlopen(f"{SWISS}/api/stac/v0.9/collections/{name}/items?bbox={box}"
                                    "&limit=50", timeout=60) as answer:
            items = json.load(answer)["features"]
        matches = (re.search(rf"_(\d{{4}})_{square}$", item["id"]) for item in items)
        found[kind] = sorted({int(match[1]) for match in matches if match})
    return found


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Choose more Swiss training scenes.")
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--out", type=Path, default=Path("splits/scenes_ch_more.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    known = json.loads(KNOWN.read_text("utf-8"))
    taken = {(s["x"], s["y"]) for s in known}
    keep_out = [(s["x"], s["y"]) for s in known if s["split"] == "val"]
    candidates = [p for p in places(20 * args.count, args.seed, keep_out) if p not in taken]
    scenes = []
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(candidates), 60):
            group = candidates[start:start + 60]
            for (x, y), years in zip(group, pool.map(lambda p: years_at(*p), group), strict=True):
                if (chosen := closest_years(years)) and len(scenes) < args.count:
                    square = f"{x // 1000}-{y // 1000}"
                    scenes.append({
                        "name": f"ch_more_{square}", "source": "ch", "landscape": "mixed",
                        "split": "train", "x": x, "y": y, "size_m": 1000, "pixel_m": 0.5,
                        "files": {k: [FILES[k].format(chosen[k], square)] for k in FILES}})
            if len(scenes) == args.count:
                break
    args.out.write_text("[\n" + ",\n".join(json.dumps(s) for s in scenes) + "\n]\n")
    print(f"{len(scenes)} scenes in {args.out}")


if __name__ == "__main__":
    main()
