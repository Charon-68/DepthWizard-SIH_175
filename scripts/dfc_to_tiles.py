"""
Turn satellite photos with building heights (DFC2023, track 2) into training tiles.

    python -m scripts.dfc_to_tiles ../data/dfc2023/rgb_dsm.zip --out ../data/training

Get `track2.zip` with a free account at https://doi.org/10.21227/mrnt-8w27. Its `train.zip` has the
photos with heights. They show New Delhi and ten other cities with pixels of 0.5 m.

The heights were made from pairs of satellite photos, for buildings only. Everything else says 0 m,
trees too. So a zero is stored as unknown, and also the outer metre of every building, where roof
and ground are smeared into each other.

A network that learns from buildings only also lifts the streets between them. With --between, the
training tiles get the heights that an earlier network gives there. Those are no measurements.

New Delhi is split by place, from south to north: two blocks and the airport for training, one
block for validation, one closed for a last check. New York stays out, since photos of the same
streets may be among the GAMUS test tiles.
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import torch
from rasterio.io import MemoryFile

from scripts.scenes_to_tiles import write_tile
from src.height_model import HeightModel, pick_device

LEFT_OUT = "NewYork"
VALIDATION, CLOSED = 28.5865, 28.5955  # New Delhi from these latitudes on. The blocks only touch
EDGE = 2  # pixels
HIGHEST = {"NewDelhi": 60}  # metres. Two airport photos say 90 and 183 m. All others stay below 43
BUILDING, UNKNOWN = 3, 255


def split_of(city: str, latitude: float) -> str:
    if city != "NewDelhi" or latitude < VALIDATION:
        return "train"
    return "val" if latitude < CLOSED else "closed"


def inside(area: np.ndarray) -> np.ndarray:
    """An area without its outer pixels. The edge of the photo is no edge of an area."""
    others = torch.from_numpy(~area).float()[None, None]
    return torch.nn.functional.max_pool2d(others, 2 * EDGE + 1, 1, EDGE)[0, 0].numpy() == 0


def read_tif(raw: bytes) -> tuple[np.ndarray, float]:
    with MemoryFile(raw) as memory, memory.open() as file:
        return file.read(), file.transform.a


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="DFC2023 track 2 as training tiles.")
    parser.add_argument("archive", type=Path, help="a zip file with the folders rgb and dsm")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--city", help="only this one, for example NewDelhi")
    parser.add_argument("--open-only", action="store_true", help="leave the closed block out")
    parser.add_argument("--between", type=Path, metavar="MODEL", help="this network tells the "
                        "heights between the buildings, for training tiles only")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    earlier = HeightModel.load(args.between, args.device) if args.between else None
    count: dict[str, int] = {}
    with zipfile.ZipFile(args.archive) as archive:
        for path in sorted(archive.namelist()):
            if not (path.startswith("rgb/") and path.endswith(".tif")):
                continue
            satellite, city, latitude, longitude = Path(path).stem.split("_")
            split = split_of(city, float(latitude))
            if city == LEFT_OUT or args.city not in (None, city) \
                    or args.open_only and split == "closed":
                continue
            photo, pixel = read_tif(archive.read(path))
            heights = read_tif(archive.read(path.replace("rgb/", "dsm/")))[0][0].astype(np.float32)
            known = inside(heights > 0) & (heights <= HIGHEST.get(city, np.inf))
            above = np.where(known, heights, np.nan)
            if earlier and split == "train":
                seen = earlier.heights(torch.from_numpy(photo[:3]), pixel).numpy()
                above = np.where(inside(heights == 0), seen.clip(min=0), above)
            write_tile(args.out, split, f"{city}_{satellite}_{latitude}_{longitude}",
                       photo[:3].transpose(1, 2, 0), above,
                       np.where(known, BUILDING, UNKNOWN), pixel)
            count[split] = count.get(split, 0) + 1
    print(", ".join(f"{split}: {n}" for split, n in sorted(count.items())))


if __name__ == "__main__":
    main()
