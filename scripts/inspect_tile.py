"""
Look at one GAMUS tile: photo, measured height and class, with numbers for each class.

    python -m scripts.inspect_tile DC_01_25
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.gamus_dataset import GamusHeightDataset

CLASSES = ("other", "ground", "low plants", "building", "water", "road", "tree")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Look at one GAMUS tile.")
    parser.add_argument("tile", help="tile id, such as DC_01_25")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_small"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--out", type=Path, help="picture to write (outputs/<tile>.png)")
    args = parser.parse_args(argv)
    try:
        tile = GamusHeightDataset(args.data, [args.tile], crop_size=None, split=args.split)[0]
    except (ValueError, OSError) as error:
        raise SystemExit(f"{error}") from error

    height, known, classes = (tile[layer][0].numpy() for layer in ("height", "mask", "class"))
    print(f"{args.tile}: {height.shape[1]} x {height.shape[0]} pixels of "
          f"{tile['metres_per_pixel']} m, not measured: {1 - known.mean():.1%}\n")
    print(f"{'class':12}{'share':>8}{'median':>9}{'highest':>9}{'below 0 m':>11}")
    for number, name in enumerate(CLASSES):
        here = height[known & (classes == number)]
        if here.size:
            print(f"{name.replace(' ', '-'):12}{(classes == number).mean():8.1%}"
                  f"{np.median(here):9.1f}{here.max():9.1f}{(here < 0).mean():11.1%}")

    figure, axes = plt.subplots(1, 3, figsize=(15, 5.4), layout="constrained")
    axes[0].imshow(tile["image"].permute(1, 2, 0))
    shown = axes[1].imshow(np.where(known, height, np.nan), cmap="viridis", vmin=0)
    figure.colorbar(shown, ax=axes[1], label="metres above ground, white: not measured")
    shown = axes[2].imshow(classes, cmap="tab10", vmin=-0.5, vmax=9.5, interpolation="nearest")
    figure.colorbar(shown, ax=axes[2], ticks=range(7), boundaries=np.arange(-0.5, 7)
                    ).ax.set_yticklabels(CLASSES)
    for axis, title in zip(axes, ("Photo", "Measured height", "Class"), strict=True):
        axis.set_title(title)
        axis.axis("off")
    out = args.out or Path("outputs") / f"{args.tile}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=90)
    plt.close(figure)
    print(f"\npicture: {out}")


if __name__ == "__main__":
    main()
