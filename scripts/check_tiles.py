"""
Find tiles whose published heights are wrong, by one rule that looks at the labels only.

    python -m scripts.check_tiles --data data/gamus_v2

Around the US Capitol, large buildings have height 0. A tile is left out when buildings cover at
least 2% of it and more than 40% of their pixels are lower than 1 m. No model is asked, so the
rule cannot favour one. The rule was fixed before any final score was computed.
"""

import argparse
from pathlib import Path

import h5py

from src.gamus_dataset import BAD_TILES, MISSING_BELOW

BUILDING, SHARE, LOW, MOST_LOW = 3, 0.02, 1.0, 0.40


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="List tiles with wrong heights.")
    parser.add_argument("--data", type=Path, nargs="+", default=[Path("data/gamus_v2")])
    parser.add_argument("--out", type=Path, default=BAD_TILES)
    args = parser.parse_args(argv)
    found, count = set(), 0
    for path in (p for folder in args.data for p in folder.glob("heights/*/*_AGL.h5")):
        name = path.stem.removesuffix("_AGL")
        labels = path.parents[2] / "classes" / path.parent.name / f"{name}_CLS.h5"
        if not labels.exists():
            continue  # still being downloaded
        count += 1
        with h5py.File(path) as heights, h5py.File(labels) as classes:
            height, building = heights["image"][:], classes["image"][:] == BUILDING
        building &= height > MISSING_BELOW
        if building.mean() >= SHARE and (low := (height[building] < LOW).mean()) > MOST_LOW:
            found.add(f"{name} {low:.0%} of building pixels are lower than {LOW:g} m")
    args.out.write_text("# Made by scripts/check_tiles.py. These tiles are never read.\n"
                        + "".join(line + "\n" for line in sorted(found)))
    print(f"{len(found)} of {count} tiles have wrong heights:", *sorted(found), sep="\n  ")


if __name__ == "__main__":
    main()
