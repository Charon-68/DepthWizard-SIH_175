"""
Fetch everything that training needs, on a computer with internet. Nothing is converted here.

    python cluster/download.py satellite gamus models      # from code/, any of the three names
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

sys.path.insert(0, str(Path(__file__).parents[1]))
from scripts import download_gamus_samples as gamus  # noqa: E402
from scripts import fetch_satellite as satellite  # noqa: E402

HERE = Path(__file__).parents[2]
MODELS = {
    "depth-anything-v2-small": ("depth-anything/Depth-Anything-V2-Small-hf",
                                "5426e4f0f36572d16453bbda7a8389317b1bef99"),
    "depth-anything-base": ("LiheYoung/depth-anything-base-hf",
                            "fbce2ff06a429af8a3fdb9296c6a922a37e43482"),
    "da3-base": ("depth-anything/DA3-BASE", "f4a6c9b3c95e41c82048423d3493a81ec3fa810e"),
    "da3-mono-large": ("depth-anything/DA3MONO-LARGE", "f465978e618db8cc79c83b8bbf24964857db1875"),
}


def patiently(what: str, work) -> None:
    for attempt in range(20):  # finished files are kept, so a new try goes on
        try:
            work()
            print(f"{what} DONE", flush=True)
            return
        except Exception as error:  # noqa: BLE001 - the hub has many error types
            print(f"  {what}, try {attempt + 1}: {type(error).__name__}", flush=True)
            time.sleep(60)
    raise SystemExit(f"{what} is not complete")


def fetch(repo: str, folder: Path, **options) -> None:
    patiently(folder.name, lambda: snapshot_download(repo, local_dir=folder, max_workers=4,
                                                     **options))


def fetch_gamus() -> None:
    def one(file):
        if not (HERE / "raw/gamus" / file).exists():
            hf_hub_download(gamus.REPO_ID, file, repo_type="dataset", revision=gamus.REVISION,
                            local_dir=HERE / "raw/gamus")

    # The final test tiles are listed too, but they are not fetched before the final test.
    tiles = json.loads(Path("splits/gpu.json").read_text("utf-8"))
    names = [name.split("/")[-2:] for split in ("train", "val") for name in tiles[split]]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, [f for split, photo in names for f in gamus.files_for(photo, split)]))


for wanted in sys.argv[1:]:
    if wanted == "satellite":
        fetch(satellite.REPO, HERE / "raw/satellite", repo_type="dataset",
              revision=satellite.REVISION, allow_patterns=["*/*_RGB.j2k", "*/*_AGL.tif", "*.json"])
    elif wanted == "gamus":
        patiently("gamus", fetch_gamus)
    elif wanted == "models":
        for name, (repo, revision) in MODELS.items():
            fetch(repo, HERE / "models" / name, revision=revision,
                  allow_patterns=["*.json", "model.safetensors", "LICENSE*", "README.md"])
