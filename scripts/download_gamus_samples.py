"""
Download GAMUS tiles from Hugging Face. A tile (photo, heights, classes) is 8 to 12 MB to
download and about 3.5 MB on disk, because it is saved compressed.

    python -m scripts.download_gamus_samples                             # 5 tiles, 58 MB
    python -m scripts.download_gamus_samples --split test --per-city 6   # 6 each: DC, NYC, PHL
    python -m scripts.download_gamus_samples --tiles splits/v2.json      # the tiles of a list

A list maps this project's splits to GAMUS files: {"val": ["train/NYC_22835_IMG.h5", ...]}.
Run the same command again after an interruption: finished files are kept.
"""

import argparse
import json
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from src.gamus_dataset import tile_id

REPO_ID = "earthflow/GAMUS"
REVISION = "a3c0e2511f06d909612406f436cf8abb4da805f5"  # so everybody gets the same files
OUTPUT_DIR = Path("data/gamus_small")
SPLITS = ("train", "val", "test")

# The first tiles this project was built on. The inspection scripts use them too.
SAMPLE_IDS = [
    "DC_01_25",
    "DC_02_24",
    "DC_02_25",
    "DC_02_27",
    "DC_03_23",
]


def part(text: str) -> slice:
    """'2/8' -> every eighth item, from the second on. So that 8 programs can share a list."""
    number, count = map(int, text.split("/"))
    if not 1 <= number <= count:
        raise ValueError
    return slice(number - 1, None, count)


def files_for(photo: str, split: str) -> list[str]:
    """The three layers of one tile, named after its photo file."""
    return [
        f"images/{split}/{photo}",
        f"heights/{split}/{tile_id(photo)}_AGL.h5",
        f"classes/{split}/{tile_id(photo)}_CLS.h5",
    ]


def choose_tiles(photos, per_city: int) -> list[str]:
    """Pick tiles evenly spaced through each city, because neighbouring tiles look alike."""
    cities = defaultdict(list)
    for photo in sorted(photos):
        cities[photo.split("_")[0]].append(photo)

    chosen = []
    for tiles in cities.values():
        count = min(per_city, len(tiles))
        chosen += [tiles[i * len(tiles) // count] for i in range(count)]
    return chosen


def list_photos(split: str) -> list[str]:
    try:
        tree = HfApi().list_repo_tree(
            REPO_ID, f"images/{split}", repo_type="dataset", revision=REVISION
        )
        return [Path(item.path).name for item in tree]
    except Exception as error:  # the hub has many error types, and not all are OSErrors
        raise ConnectionError(f"cannot list the tiles ({error})") from error


def is_complete(path: Path) -> bool:
    try:
        with h5py.File(path) as file:
            return "image" in file
    except OSError:  # not there, or cut off
        return False


def save_compact(source: Path, target: Path) -> None:
    """Rewrite one layer compressed. The loader reads it like the original."""
    with h5py.File(source) as file:
        layer = file["image"][:]
    options = {"compression": "gzip", "chunks": (min(256, len(layer)),) * 2 + layer.shape[2:]}
    if target.name.endswith("_AGL.h5"):
        layer = np.where(np.isfinite(layer), layer, -5).astype(np.float32)
        options["scaleoffset"] = 2  # two decimals: centimetres
    else:
        layer = layer.astype(np.uint8)
        options["shuffle"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_suffix(".part")
    with h5py.File(unfinished, "w") as file:
        file.create_dataset("image", data=layer, **options)
    os.replace(unfinished, target)


def download_tile(photo: str, split: str, save_as: str, out: Path, raw: Path | None = None) -> None:
    """
    Fetch what is missing of one tile. `split` is GAMUS's, `save_as` is this project's. `raw` is a
    folder that already holds the files of GAMUS.
    """
    for name, target in zip(files_for(photo, split), files_for(photo, save_as), strict=True):
        if is_complete(out / target):
            continue
        if raw:
            save_compact(raw / name, out / target)
            continue
        with tempfile.TemporaryDirectory() as folder:
            source = hf_hub_download(
                REPO_ID, name, repo_type="dataset", revision=REVISION, local_dir=Path(folder)
            )
            save_compact(Path(source), out / target)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download GAMUS tiles from Hugging Face.")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--per-city", type=int, help="tiles per city, instead of the 5 defaults")
    parser.add_argument("--tiles", type=Path, help="a JSON list of tiles for each split")
    parser.add_argument("--raw", type=Path, help="use the files in this folder, no internet")
    parser.add_argument("--part", type=part, default=slice(None), help="2/8: every eighth tile, "
                        "from the second on, when 8 programs share the work")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    try:
        if args.tiles:
            listed = json.loads(args.tiles.read_text("utf-8"))
            wanted = [
                (name.split("/")[1], name.split("/")[0], split)
                for split in SPLITS for name in listed.get(split, [])
            ]
        elif args.per_city:
            photos = choose_tiles(list_photos(args.split), args.per_city)
            wanted = [(photo, args.split, args.split) for photo in photos]
        elif args.split == "train":
            wanted = [(f"{sample_id}_RGB.h5", "train", "train") for sample_id in SAMPLE_IDS]
        else:
            parser.error(f"--split {args.split} needs --per-city")

        wanted = wanted[args.part]
        print(f"{REPO_ID}: {len(wanted)} tiles -> {args.out}")
        with ThreadPoolExecutor(6) as pool:
            jobs = pool.map(lambda tile: download_tile(*tile, args.out, args.raw), wanted)
            for done, _ in enumerate(jobs, 1):
                if done % max(1, len(wanted) // 20) == 0 or done == len(wanted):
                    print(f"  {done}/{len(wanted)} tiles", flush=True)
    except OSError as error:  # every network, disk and permission error is one
        raise SystemExit(
            f"The download stopped: {error}\nCheck your internet connection and free disk space. "
            "Run the same command again to carry on where it stopped."
        ) from error


if __name__ == "__main__":
    main()
