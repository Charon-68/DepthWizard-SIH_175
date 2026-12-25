"""
Draw the README images from real tiles and the trained model.

    python -m scripts.make_figures --checkpoint runs/unet/best.pt

Photos and measured heights: GAMUS (Xiong et al. 2023), CC BY 4.0.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from scripts.evaluate import DATA, load_model
from src.flythrough import Camera, render_frame
from src.gamus_dataset import GamusHeightDataset
from src.metrics import pick_device
from src.model import predict_height

ASSETS = Path("docs/assets")
HERO_TILE = "NYC_18254"
COMPARED = ("NYC_18254", "PHL_5091")
GSD = 0.33

THEMES = {
    "light": {"sky": (255, 255, 255), "ink": "#191919", "muted": "#666666"},
    "dark": {"sky": (13, 17, 23), "ink": "#efefef", "muted": "#9c9c9c"},
}
# One hue from dark to light: low is dark, high is bright.
HEIGHT = LinearSegmentedColormap.from_list("height", ["#0b1a2e", "#1f5fae", "#7fb6f2", "#f4f9ff"])

plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"]


def load_tile(data: Path, tile: str) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    sample = GamusHeightDataset(data, [tile], crop_size=None, split="test")[0]
    image = sample["image"]
    rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return image, rgb, np.where(sample["mask"][0], sample["height"][0], 0)


def draw_hero(rgb: np.ndarray, height: np.ndarray, theme: str) -> None:
    """One tile that rises from a flat photo on the left to full height on the right."""
    c = THEMES[theme]
    position = np.linspace(0, 1, height.shape[1])
    rise = np.clip((position - 0.25) / 0.45, 0, 1)
    rising = height * (rise * rise * (3 - 2 * rise))
    span = height.shape[0] * GSD
    camera = Camera(x=height.shape[1] / 2, y=height.shape[0] + 0.62 * span / GSD,
                    altitude=0.62 * span, heading=0, pitch=0.465)
    size = (1600, 560)
    big = render_frame(rgb, rising, camera, (size[0] * 2, size[1] * 2), GSD, 0.98, c["sky"])
    scene = Image.fromarray(big).resize(size, Image.Resampling.BOX)

    figure = plt.figure(figsize=(16, 7), dpi=100, facecolor=np.array(c["sky"]) / 255)
    figure.figimage(np.array(scene), 0, 0)
    figure.text(0.04, 0.885, "DepthWizard", fontsize=46, weight="bold", color=c["ink"])
    figure.text(0.04, 0.825, "One photo from above in. Heights and a 3D flythrough out.",
                fontsize=20, color=c["muted"])
    save(figure, f"hero-{theme}.jpg")


def draw_comparison(tiles: list, theme: str) -> None:
    """Photo, measured height and predicted height on one colour scale."""
    c = THEMES[theme]
    figure, axes = plt.subplots(
        len(tiles), 3, figsize=(12, 4 * len(tiles) + 0.9), dpi=100, squeeze=False,
        facecolor=np.array(c["sky"]) / 255, layout="constrained",
    )
    for row, (name, rgb, measured, predicted) in zip(axes, tiles, strict=True):
        for axis, image in zip(row, (rgb, measured, predicted), strict=True):
            shown = axis.imshow(image, cmap=HEIGHT, vmin=0, vmax=25)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
        row[0].set_ylabel(name, color=c["muted"], fontsize=13)
    for axis, title in zip(axes[0], ("Photo (input)", "Measured height", "Predicted height"),
                           strict=True):
        axis.set_title(title, color=c["ink"], fontsize=15, loc="left")
    bar = figure.colorbar(shown, ax=axes, location="bottom", shrink=0.4, aspect=40, pad=0.02,
                          extend="max")
    bar.set_label("Metres above ground", color=c["muted"], fontsize=12)
    bar.ax.tick_params(colors=c["muted"], length=0)
    bar.outline.set_visible(False)
    save(figure, f"comparison-{theme}.jpg")


def save(figure, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.savefig(ASSETS / name, facecolor=figure.get_facecolor(),
                   pil_kwargs={"quality": 86, "optimize": True})
    plt.close(figure)
    print(f"  {ASSETS / name} ({(ASSETS / name).stat().st_size // 1024} KB)")


def main():
    parser = argparse.ArgumentParser(description="Draw the README images.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/unet/best.pt"))
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()

    model, _ = load_model(args.checkpoint, pick_device())
    compared = []
    for name in COMPARED:
        image, rgb, measured = load_tile(args.data, name)
        compared.append((name, rgb, measured, predict_height(model, image).numpy()))
    _, rgb, measured = load_tile(args.data, HERO_TILE)
    for theme in THEMES:
        draw_hero(rgb, measured, theme)
        draw_comparison(compared, theme)


if __name__ == "__main__":
    main()
