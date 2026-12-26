"""
Choose which GAMUS tiles are used for training, validation and the final test.

    python -m scripts.make_splits        # writes splits/v2.json, the list this project uses
    python -m scripts.make_splits --train 9999 --out splits/gpu.json     # all that is allowed

GAMUS's own splits are not enough: it has no New York validation tiles, and in Washington DC
almost every test tile touches a training tile. The rules here:

- test: official test tiles, never scored before, away from every tile an earlier model used;
- val: official validation tiles for DC and Philadelphia, and for New York the western edge of
  the official training area, which no training tile touches;
- train: official training tiles that touch no validation or test tile.
"""

import argparse
import json
from pathlib import Path

from scripts.download_gamus_samples import list_photos
from src.gamus_dataset import tile_id

OUT = Path("splits/v2.json")
TILES = {"test": 50, "val": 20, "train": 320}  # per city
# New York ids count down columns of 185 tiles, from the west: the borders of tiles n and n + 1
# match, and so do those of n and n + 185. Official test tiles end at column 123.
NYC_COLUMN = 185
NYC_VAL_COLUMNS = range(123, 137)
PHL_GAP = 100  # Philadelphia's columns differ in length, up to about 96 ids, so skip a whole one

# The 18 test tiles and the 52 train and validation tiles behind the first published model.
SCORED_BEFORE = Path("splits/v1_test.txt")
USED_BEFORE = Path("splits/v1_train_val.txt")


def grid(tile: str) -> tuple[str, int, int]:
    """City and two grid positions. Only the distances matter, so their order does not."""
    city, *numbers = tile.split("_")
    if city == "NYC":
        return city, *divmod(int(numbers[0]), NYC_COLUMN)
    if city == "PHL":
        return city, 0, int(numbers[0])
    return city, int(numbers[0]), int(numbers[1])


def is_near(a: str, b: str) -> bool:
    """Do two tiles touch, even at a corner? A tile is near itself."""
    (city, row, column), (other, other_row, other_column) = grid(a), grid(b)
    reach = PHL_GAP if city == "PHL" else 1
    return (city == other and abs(row - other_row) <= 1
            and abs(column - other_column) <= reach)


def away_from(photos: list[str], tiles: list[str]) -> list[str]:
    return [p for p in photos if not any(is_near(tile_id(p), tile) for tile in tiles)]


def spread(items: list, count: int) -> list:
    """Evenly spaced picks, because neighbouring tiles look alike."""
    count = min(count, len(items))
    return [items[i * len(items) // count] for i in range(count)]


def choose(official: dict[str, list[str]], scored: list[str], used: list[str],
           train_tiles: int = TILES["train"]) -> dict:
    chosen = {split: [] for split in TILES}
    for city in ("DC", "NYC", "PHL"):
        of_city = {s: sorted((p for p in names if p.startswith(city)),
                             key=lambda p: grid(tile_id(p))) for s, names in official.items()}
        if city == "PHL":  # the earlier tiles are spread everywhere, so avoid only touching ids
            earlier = {int(t.split("_")[1]) + step
                       for t in scored + used if t.startswith(city) for step in (-1, 0, 1)}
            free = [p for p in of_city["test"] if grid(tile_id(p))[2] not in earlier]
        else:
            free = away_from(of_city["test"], scored + used)
        test = spread(free, TILES["test"])

        if city == "NYC":
            val_pool = [("train", p) for p in of_city["train"]
                        if grid(tile_id(p))[1] in NYC_VAL_COLUMNS]
        else:
            val_pool = [("val", p) for p in of_city["val"]]
        test_ids = [tile_id(p) for p in test]
        keep = set(away_from([p for _, p in val_pool], test_ids))
        val = spread([(s, p) for s, p in val_pool if p in keep], TILES["val"])

        # All of the New York validation area stays out of training, not only the chosen tiles.
        held_out = test_ids + [tile_id(p) for _, p in (val_pool if city == "NYC" else val)]
        train = spread(away_from(of_city["train"], held_out), train_tiles)
        chosen["test"] += [f"test/{p}" for p in test]
        chosen["val"] += [f"{s}/{p}" for s, p in val]
        chosen["train"] += [f"train/{p}" for p in train]
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description="Choose tiles for each split.")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--train", type=int, default=TILES["train"], metavar="N",
                        help="training tiles per city. Validation and test stay the same")
    args = parser.parse_args(argv)
    scored, used = SCORED_BEFORE.read_text("utf-8").split(), USED_BEFORE.read_text("utf-8").split()
    chosen = choose({s: list_photos(s) for s in ("train", "val", "test")}, scored, used, args.train)
    args.out.write_text(json.dumps({"scored_before": scored, **chosen}, indent=0) + "\n")
    for split, names in chosen.items():
        cities = [name.split("/")[1].split("_")[0] for name in names]
        print(split, len(names), {city: cities.count(city) for city in sorted(set(cities))})


if __name__ == "__main__":
    main()
