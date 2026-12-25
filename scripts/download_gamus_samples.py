"""
Download GAMUS tiles from Hugging Face. Each tile is about 11.5 MB (photo, heights, classes).

    python -m scripts.download_gamus_samples                             # 5 tiles, 58 MB
    python -m scripts.download_gamus_samples --split test --per-city 6   # 6 each: DC, NYC, PHL
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from src.gamus_dataset import tile_id

REPO_ID = "earthflow/GAMUS"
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
    tree = HfApi().list_repo_tree(REPO_ID, f"images/{split}", repo_type="dataset")
    return [Path(item.path).name for item in tree]


def main():
    parser = argparse.ArgumentParser(description="Download GAMUS tiles from Hugging Face.")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--per-city", type=int, help="tiles per city, instead of the 5 defaults")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    if args.per_city:
        photos = choose_tiles(list_photos(args.split), args.per_city)
    elif args.split == "train":
        photos = [f"{sample_id}_RGB.h5" for sample_id in SAMPLE_IDS]
    else:
        parser.error(f"--split {args.split} needs --per-city")

    files = [name for photo in photos for name in files_for(photo, args.split)]
    print(f"{REPO_ID} {args.split}: {len(photos)} tiles, {len(files)} files -> {args.out}")

    # Files that are already there and complete are not downloaded again.
    with ThreadPoolExecutor(4) as pool:
        jobs = pool.map(
            lambda name: hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=args.out),
            files,
        )
        for done, path in enumerate(jobs, 1):
            print(f"  [{done}/{len(files)}] {Path(path).name}")


if __name__ == "__main__":
    main()
