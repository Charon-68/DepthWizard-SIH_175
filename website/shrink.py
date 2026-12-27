"""
Make light files of the scenes, so that the website loads all of them in the background.

    python -m website.shrink            # after website.export, for ../website/scenes

Next to layers.bin and photo.webp each scene gets light.bin and light.webp, about 40% of the size.
The full files stay. What is different: heights in steps of 1 cm instead of 1 mm, no layer that
follows from the others, shading and kinds at half the grid, the photo at most 2048 pixels wide.
phone.bin and phone.webp are half as fine in each direction, as phones draw it.
It is for the picture only. Scores come from the full numbers.
"""

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

SCENES = Path(__file__).parents[2] / "website" / "scenes"
STEP = 0.01  # metres
WIDEST = 2048


def read_layer(packed: bytes, where: dict) -> np.ndarray:
    data = zlib.decompress(packed[where["from"] : where["from"] + where["bytes"]])
    planes = np.frombuffer(data, np.uint8).reshape(where["shape"])
    if "low" not in where:
        return planes
    numbers = planes[0].astype(np.uint16) << 8 | planes[1]
    if where.get("delta"):
        numbers = np.cumsum(numbers, axis=1, dtype=np.uint16)
    return np.where(numbers > 0, where["low"] + (numbers - 1.0) * where["step"], np.nan)


def smaller(plane: np.ndarray, times: int) -> np.ndarray:
    rows, columns = plane.shape
    size = (columns // times, rows // times)
    return np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BOX))


def write(folder: Path, about: dict, kind: str, every: int, widest: int) -> None:
    """One set of files. `every`: 1 keeps each row and column, 2 every second."""
    full = (folder / "layers.bin").read_bytes()
    parts, layers, size = [], {}, 0

    def add(name: str, planes: np.ndarray, **more) -> None:
        nonlocal size
        packed = zlib.compress(np.ascontiguousarray(planes).tobytes(), 9)
        layers[name] = {"from": size, "bytes": len(packed), "shape": list(planes.shape), **more}
        parts.append(packed)
        size += len(packed)

    for name, where in about["layers"].items():
        values = read_layer(full, where)
        if "low" in where:
            # The surface is our heights plus the large shapes of the terrain, if there is one.
            if name == "surface":
                continue
            if name != "blocks":
                rows, columns = (size // every for size in values.shape)
                values = values[::every, ::every][:rows, :columns]
            low = float(np.nanmin(values))
            step = max((float(np.nanmax(values)) - low) / 65534, STEP)
            numbers = np.nan_to_num(np.round((values - low) / step) + 1, nan=0).astype(np.uint16)
            # The difference from the neighbour on the left, modulo 65536, packs better.
            steps = np.diff(numbers, axis=1, prepend=np.uint16(0))
            add(
                name,
                np.stack([steps >> 8, steps & 255]).astype(np.uint8),
                low=low,
                step=step,
                delta=True,
            )
        elif name == "sky":
            add(name, smaller(values, 2 * every))
        elif name == "kinds":
            add(name, np.stack([smaller(plane, 2 * every) for plane in values]))
        else:
            add(name, values)
    (folder / f"{kind}.bin").write_bytes(b"".join(parts))
    with Image.open(folder / "photo.webp") as photo:
        photo = photo.convert("RGB")
        photo.thumbnail((widest, widest), Image.Resampling.LANCZOS)
        photo.save(folder / f"{kind}.webp", quality=78, method=6)
    about[kind] = {"layers": layers, "bytes": size + (folder / f"{kind}.webp").stat().st_size}


def shrink(folder: Path) -> None:
    about = json.loads((folder / "scene.json").read_text("utf-8"))
    write(folder, about, "light", 1, WIDEST)
    write(folder, about, "phone", 2, WIDEST // 2)
    (folder / "scene.json").write_text(json.dumps(about, separators=(",", ":")), "utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Make light files of the website's scenes.")
    parser.add_argument("--scenes", type=Path, default=SCENES)
    for scene in sorted(parser.parse_args(argv).scenes.glob("*/scene.json")):
        folder = scene.parent
        shrink(folder)
        before = sum((folder / name).stat().st_size for name in ("layers.bin", "photo.webp"))
        about = json.loads(scene.read_text("utf-8"))
        light, phone = (about[kind]["bytes"] / 1e6 for kind in ("light", "phone"))
        print(f"{folder.name}: {before / 1e6:.1f} MB to {light:.1f} MB, phones {phone:.1f} MB")


if __name__ == "__main__":
    main()
