"""
Every tile of Hong Kong on one picture: the photo with the edges of tall things in red, and the heights (white is 100 m, blue was
not measured). Run from ~/depthwizard on Prajna:   python hongkong_look.py data/hongkong/T11-NW-D look/hk_tiles.jpg
"""
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

root, out = Path(sys.argv[1]), sys.argv[2]
cells = []
for path in sorted(root.glob("images/*/HK_*.h5")):
    name = path.stem.removesuffix("_RGB")
    with h5py.File(path) as a, h5py.File(root / "heights" / path.parent.name / f"{name}_AGL.h5") as b:
        photo, height = a["image"][::2, ::2], b["image"][::2, ::2]
    missing = height < -1
    edge = (np.hypot(*np.gradient(np.where(missing, 0, height))) > 8)
    marked = photo.copy()
    marked[edge] = (255, 0, 0)
    grey = np.repeat((height / 100 * 255).clip(0, 255).astype("uint8")[..., None], 3, 2)
    grey[missing] = (40, 70, 160)
    cell = Image.fromarray(np.hstack([marked, grey])).resize((750, 300))
    good = height[~missing]
    ImageDraw.Draw(cell).text((6, 4), f"{name}  over 20 m: {(good > 20).mean():.0%}  highest {good.max():.0f} m", fill=(255, 255, 0))
    cells.append(np.asarray(cell))
    print(f"{name} measured {1 - missing.mean():.0%}  over 20 m {(good > 20).mean():.1%}  over 50 m {(good > 50).mean():.1%}  highest {good.max():.0f} m")
while len(cells) % 3:
    cells.append(np.zeros_like(cells[0]))
Image.fromarray(np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)])).save(out, quality=82)
