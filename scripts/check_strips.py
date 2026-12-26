"""
Find strips in which the published heights of Philadelphia are not measured but drawn straight.

    python -m scripts.check_strips --data data/gamus_v2 --source PHL

The survey came in square pieces. Along many of their edges, points are missing for 10 to 25 m, and
the gap was bridged by a straight line in every row (or every column). In a wood or a street each
line begins at another height, so the strip looks like a bar code.

The rule looks at the heights alone, no model is asked: over 24 pixels (6 m), two neighbouring
lines are both straight to 2 cm but more than 1 m apart. Where that happens in at least 5 places
one above the other, there is a strip. It finds none in the 1,952 training tiles of Washington and
New York, and 24 of 24 finds drawn at random in Philadelphia were strips. Perfectly smooth terraces
exactly along the edges of a tile would look the same to it. That would cost a few good columns.

Training treats the strips as not measured (--strips). Photos and other heights of the tile stay.
"""

import argparse
import os
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

from src.gamus_dataset import MISSING_BELOW

SPAN, STRAIGHT, STEP, PLACES = 24, 0.02, 1.0, 5
OUT = Path(__file__).resolve().parents[1] / "splits" / "bad_strips.txt"


def _columns(height: np.ndarray) -> list[tuple[int, int]]:
    """First column and the one after the last, of each strip that runs from top to bottom."""
    bent = np.abs(np.diff(height, 2, axis=1)) >= STRAIGHT
    count = np.cumsum(np.pad(bent, ((0, 0), (1, 0))), axis=1, dtype=np.int32)
    straight = count[:, SPAN:] == count[:, :-SPAN]  # from here over SPAN + 2 pixels
    middle = SPAN // 2 + 1
    steps = np.abs(np.diff(height, axis=0))[:, middle:middle + straight.shape[1]] > STEP
    starts = np.flatnonzero((straight[:-1] & straight[1:] & steps).sum(0) >= PLACES)
    pieces = np.split(starts, np.flatnonzero(np.diff(starts) > SPAN) + 1) if len(starts) else []
    return [(int(piece[0]), int(piece[-1]) + SPAN + 2) for piece in pieces]


def find_strips(height: np.ndarray) -> list[tuple[str, int, int]]:
    height = np.where(np.isfinite(height) & (height > MISSING_BELOW), height, 0)
    return [("columns", *strip) for strip in _columns(height)] + \
        [("rows", *strip) for strip in _columns(height.T)]


def _look(path: Path) -> tuple[str, list]:
    with h5py.File(path) as file:
        return path.stem.removesuffix("_AGL"), find_strips(file["image"][:].astype(np.float32))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="List strips with heights that nobody measured.")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--source", default="PHL", help="first part of the names of the tiles")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    paths = sorted((args.data / "heights" / args.split).glob(f"{args.source}_*_AGL.h5"))
    with Pool(min(6, os.cpu_count() or 1)) as pool:
        found = {name: strips for name, strips in pool.imap(_look, paths, 8) if strips}
    args.out.write_text(
        "# Made by scripts/check_strips.py. Heights in these strips are not used in training.\n"
        + "".join(f"{name} {kind} {first} {last}\n" for name, strips in found.items()
                  for kind, first, last in strips), encoding="utf-8")
    print(f"{len(found)} of {len(paths)} tiles have strips, "
          f"{sum(map(len, found.values()))} together")


if __name__ == "__main__":
    main()
