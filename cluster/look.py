"""
Draw photo and heights of 20 tiles from each source side by side, to see whether they fit.

    python cluster/look.py ../data/training ../look      # from code/
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

SIDE = 300  # pixels of one picture


def colours(height: np.ndarray, top: float) -> np.ndarray:
    """Dark blue is the ground, yellow is `top` metres, grey is unknown."""
    share = np.clip(height / top, 0, 1)[..., None]
    low, middle, high = (np.array(c, float) for c in ((20, 25, 80), (30, 160, 140), (255, 230, 40)))
    painted = np.where(share < 0.5, low + (middle - low) * share * 2,
                       middle + (high - middle) * (share * 2 - 1))
    return np.where(np.isnan(height)[..., None], 128, painted).astype(np.uint8)


def pair(photo: Path, root: Path) -> Image.Image:
    split, name = photo.parent.name, photo.name.rsplit("_", 1)[0]
    with h5py.File(photo) as file, h5py.File(root / f"heights/{split}/{name}_AGL.h5") as other:
        rgb, height = file["image"][:], other["image"][:].astype(float)
        lean = file["image"].attrs.get("lean")
    height[height < -4] = np.nan
    side = min(len(rgb), 600)  # a part in the middle, so that single houses can be seen
    corner = (len(rgb) - side) // 2
    rgb, height = (x[corner:corner + side, corner:corner + side] for x in (rgb, height))
    top = max(5.0, float(np.nanpercentile(height, 99))) if np.isfinite(height).any() else 5.0
    painted = colours(height, top)
    # Edges of the heights are drawn into the photo: they must follow roofs and crowns.
    steps = np.hypot(*np.gradient(np.nan_to_num(height))) > max(1.0, top / 10)
    marked = np.where(steps[..., None], (255, 40, 40), rgb[..., :3]).astype(np.uint8)
    sheet = Image.new("RGB", (3 * SIDE, SIDE + 14), "white")
    for i, picture in enumerate((rgb[..., :3], marked, painted)):
        sheet.paste(Image.fromarray(picture.astype(np.uint8)).resize((SIDE, SIDE)), (i * SIDE, 14))
    text = f"{split} {name}  yellow {top:.0f} m  known {np.isfinite(height).mean():.0%}"
    if lean is not None:
        text += f"  lean {lean[0]:.2f}, {lean[1]:.2f}"
        x, y = SIDE / 2, 14 + SIDE / 2
        ImageDraw.Draw(sheet).line((x, y, x + 40 * lean[1], y + 40 * lean[0]), "yellow", 3)
    ImageDraw.Draw(sheet).text((2, 1), text, "black")
    return sheet


def main(root: str, out: str, count: int = 20) -> None:
    root, sources = Path(root), {}
    for photo in sorted(root.glob("images/*/*.h5")):
        sources.setdefault(photo.name.split("_")[0], []).append(photo)
    Path(out).mkdir(parents=True, exist_ok=True)
    for source, photos in sources.items():
        chosen = [photos[int(i)] for i in np.linspace(0, len(photos) - 1, min(count, len(photos)))]
        pairs = [pair(photo, root) for photo in chosen]
        width, height = pairs[0].size
        sheet = Image.new("RGB", (2 * width, -(-len(pairs) // 2) * height), "white")
        for i, picture in enumerate(pairs):
            sheet.paste(picture, (i % 2 * width, i // 2 * height))
        sheet.save(Path(out) / f"{source}.jpg", quality=85)
        print(source, len(photos), "tiles", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
