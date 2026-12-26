"""
Do our versions of the networks still see near and far in ordinary pictures?

    python cluster/check_near.py PICTURES OUT      # from code/, a folder of JPG files

Prints how well each network agrees with Depth Anything V1 Base (1 is the same order of near and
far), and does the same with a DA3 Base that was broken on purpose, to show that a mistake in
our version would be noticed.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
from cluster.check_gpu import MODELS, NAMES, alike  # noqa: E402
from src import da3  # noqa: E402
from src.networks import build, examine  # noqa: E402

BROKEN = {
    "no turning": lambda: setattr(da3, "turn", lambda x, places: x),
    "no pattern of waves": lambda: setattr(da3, "add_place", lambda x: x),
}


def grey(height: torch.Tensor) -> np.ndarray:
    ranks = height.flatten().argsort().argsort().reshape(height.shape).float()
    return (ranks / ranks.max() * 255).byte().numpy()


def main(pictures: str, out: str) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    photos = {}
    for path in sorted(Path(pictures).glob("*.jpg")):
        photo = Image.open(path).convert("RGB")
        photo.thumbnail((518, 518))
        photos[path.stem] = torch.from_numpy(np.array(photo)).permute(2, 0, 1).float() / 255
    whole = {"turn": da3.turn, "add_place": da3.add_place}
    first, rows = {}, {name: [np.array(p.permute(1, 2, 0) * 255, np.uint8)]
                       for name, p in photos.items()}
    trials = [(name, None) for name in NAMES] + [("da3-base", fault) for fault in BROKEN]
    for name, fault in trials:
        for part, original in whole.items():
            setattr(da3, part, original)
        if fault:
            BROKEN[fault]()
        network, line = build(name, MODELS / NAMES[name]).to(device), []
        for title, photo in photos.items():
            near = examine(network, photo)["height"]
            first.setdefault(title, near)
            line.append(f"{title} {alike(near, first[title]):.3f}")
            rows[title].append(np.repeat(grey(near)[..., None], 3, 2))
        print(f"{name}{', ' + fault if fault else ''}: {', '.join(line)}", flush=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    for title, row in rows.items():
        Image.fromarray(np.hstack(row)).save(Path(out) / f"near_{title}.jpg", quality=90)


if __name__ == "__main__":
    main(*sys.argv[1:])
