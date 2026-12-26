"""
Fetch real satellite photos with laser heights: the Overhead Geopose set (US3D, CC BY 4.0).

    python -m scripts.fetch_satellite --out data/training         # 43 GB to download

Tall things lean in these photos, because the satellites looked from the side. The set tells how
much and which way. Training uses Buenos Aires (ARG), Jacksonville (JAX) and Omaha (OMA). All of
Atlanta stays out, for validation: the set shows most places several times, so only a whole
city that was never seen is an honest test.

The copy used here has no pixel sizes. They are estimated from the lean (see estimate_pixel), or
read from the table of the original set with --sizes. Run the command again after a stop:
finished photos are kept.

Where the computer that does the work has no internet, download first and convert later:

    hf download Zazpirine/DFC2019-ranked --repo-type dataset --local-dir raw/satellite \\
        --revision 11626e9764f468b6ef65c9ce291f46c37830896c
    python -m scripts.fetch_satellite --raw raw/satellite --out data/training
"""

import argparse
import csv
import json
import math
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from huggingface_hub import HfApi, hf_hub_download
from rasterio.io import MemoryFile

from scripts.download_gamus_samples import is_complete, part
from scripts.make_splits import spread
from scripts.scenes_to_tiles import write_tile

REPO = "Zazpirine/DFC2019-ranked"
REVISION = "11626e9764f468b6ef65c9ce291f46c37830896c"
HELD_OUT = "ATL"
MISSING = 65535  # heights are whole centimetres

# Pixel size straight below the satellite, and its height above the ground, in metres.
# Atlanta was photographed by WorldView-2, the others by WorldView-3.
WORLDVIEW_2, WORLDVIEW_3 = (0.46, 770e3), (0.31, 617e3)
EARTH = 6371e3


def list_files() -> list[str]:
    return HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)


def read_file(name: str) -> bytes:
    with tempfile.TemporaryDirectory() as folder:  # checks the size, and goes on after a break
        return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION,
                                    local_dir=folder)).read_bytes()


def estimate_pixel(city: str, lean: float) -> float:
    """
    Metres per pixel, from how many pixels a top is shifted per metre of height.

    A satellite that looks from the side is further away and sees the ground stretched, so its
    pixels grow with the angle. The angle follows from the shift, once the pixel size is known.
    """
    nadir, altitude = WORLDVIEW_2 if city == HELD_OUT else WORLDVIEW_3
    pixel = nadir
    for _ in range(30):
        angle = math.atan(lean * pixel)  # from the vertical, at the ground
        away = math.sqrt((EARTH + altitude) ** 2 - (EARTH * math.sin(angle)) ** 2) \
            - EARTH * math.cos(angle)
        pixel = nadir * away / altitude / math.sqrt(math.cos(angle))
    return pixel


def read_raster(raw: bytes) -> np.ndarray:
    with MemoryFile(raw) as memory, memory.open() as file:
        return file.read()


def convert(name: str, split: str, out: Path, sizes: dict[str, float], read) -> None:
    tile = Path(name).name
    if is_complete(out / "images" / split / f"{tile}_RGB.h5"):
        return
    flow = json.loads(read(f"{name}_VFLOW.json"))
    amount, angle = flow["scale"] * 100, flow["angle"]  # pixels per metre
    lean = None
    if math.isfinite(amount) and math.isfinite(angle):
        # The set gives the way from a top back to its foot: cos down and sin across. Checked on
        # photos with tall walls, where the height grows along the opposite way.
        lean = (-amount * math.cos(angle), -amount * math.sin(angle))
    pixel = sizes.get(tile) or estimate_pixel(tile.split("_")[0], amount if lean else 0)
    heights = read_raster(read(f"{name}_AGL.tif"))[0]
    above = np.where(heights == MISSING, np.nan, heights / 100)
    rgb = read_raster(read(f"{name}_RGB.j2k"))[:3].transpose(1, 2, 0)
    if rgb.shape[:2] != above.shape or rgb.dtype != np.uint8:
        raise ValueError(f"photo {rgb.shape} {rgb.dtype} does not fit heights {above.shape}")
    write_tile(out, split, tile, rgb, above, np.full(above.shape, 255), pixel, lean)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Fetch satellite photos with laser heights.")
    parser.add_argument("--out", type=Path, default=Path("data/training"))
    parser.add_argument("--val", type=int, default=60, help="photos of Atlanta to keep")
    parser.add_argument("--train", type=int, default=99999, help="at most this many of the others")
    parser.add_argument("--sizes", type=Path, help="a table with the columns id, city and gsd")
    parser.add_argument("--raw", type=Path, help="use the files in this folder, no internet")
    parser.add_argument("--part", type=part, default=slice(None), help="2/8: every eighth photo, "
                        "from the second on, when 8 programs share the work")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    sizes = {}
    if args.sizes:
        with args.sizes.open() as file:
            sizes = {f"{row['city']}_{row['id']}": float(row["gsd"])
                     for row in csv.DictReader(file)}

    if args.raw:
        files = {str(path.relative_to(args.raw)) for path in args.raw.glob("*/*.*")}
    else:
        files = set(list_files())
    read = (lambda name: (args.raw / name).read_bytes()) if args.raw else read_file
    photos = sorted((name.removesuffix("_RGB.j2k") for name in files if name.endswith("_RGB.j2k")
                     and {name.replace("_RGB.j2k", end) for end in ("_AGL.tif", "_VFLOW.json")}
                     <= files), key=lambda name: Path(name).name)
    held_out = [p for p in photos if Path(p).name.startswith(HELD_OUT)]
    others = [p for p in photos if p not in set(held_out)]
    wanted = [(p, "val") for p in spread(held_out, args.val)] \
        + [(p, "train") for p in spread(others, args.train)]
    wanted = wanted[args.part]
    failed = []

    def run(job):
        try:
            convert(*job, args.out, sizes, read)
        except Exception as error:  # one broken photo must not stop thousands
            failed.append(job[0])
            print(f"  FAILED {job[0]}: {type(error).__name__}: {error}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        for done, _ in enumerate(pool.map(run, wanted), 1):
            if done % 100 == 0 or done == len(wanted):
                print(f"  {done}/{len(wanted)} photos", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(wanted)} photos failed. Run the same command "
                         "again to retry only those.")


if __name__ == "__main__":
    main()
