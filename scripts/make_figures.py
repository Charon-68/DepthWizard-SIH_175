"""
Draw the README pictures from tiles that were never used for training or choosing.

    python -m scripts.make_figures --model models/depthwizard-v2.safetensors

The compared tiles are not picked by eye: in each city it is the one whose error is in the middle.
Photos and measured heights: GAMUS (Xiong et al. 2023), CC BY 4.0.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from src.flythrough import Camera, render_frame
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
from src.scores import TileScores

HERO_SIZE = (1600, 560)  # the 3D scene. The title needs a quarter of that height on top
CITIES = {"DC": "Washington DC", "NYC": "New York", "PHL": "Philadelphia"}
THEMES = {
    "light": {"sky": (255, 255, 255), "ink": "#191919", "muted": "#666666"},
    "dark": {"sky": (13, 17, 23), "ink": "#efefef", "muted": "#9c9c9c"},
}
# One hue from dark to light: low is dark, high is bright.
HEIGHT = LinearSegmentedColormap.from_list("height", ["#0b1a2e", "#1f5fae", "#7fb6f2", "#f4f9ff"])

plt.rcParams["font.sans-serif"] = ["Avenir Next", "Helvetica Neue", "Arial", "DejaVu Sans"]


def middle_tiles(scores: TileScores) -> list[str]:
    """One tile per city: as many tiles of that city are better as are worse."""
    chosen = []
    for city in scores.places():
        of_city = [tile for tile in scores.tiles if tile.split("_")[0] == city]
        error = {tile: scores.tiles[tile][0][2] / scores.tiles[tile][0][0] for tile in of_city}
        chosen.append(sorted(of_city, key=error.get)[len(of_city) // 2])
    return chosen


def draw_hero(tile: dict, theme: str, out: Path) -> None:
    """One tile that rises from a flat photo on the left to full height on the right."""
    c, pixel, height = THEMES[theme], tile["pixel"], tile["estimate"]
    rows, columns = height.shape
    rise = np.clip((np.linspace(0, 1, columns) - 0.25) / 0.45, 0, 1)
    rising = height * (rise * rise * (3 - 2 * rise))
    span = rows * pixel
    camera = Camera(x=columns / 2, y=rows + 0.62 * span / pixel, altitude=0.62 * span,
                    heading=0, pitch=0.465)
    width, high = HERO_SIZE
    big = render_frame(tile["rgb"], rising, camera, (width * 2, high * 2), pixel, 0.98, c["sky"])
    scene = Image.fromarray(big).resize(HERO_SIZE, Image.Resampling.BOX)

    figure = plt.figure(figsize=(width / 100, high / 80), dpi=100,
                        facecolor=np.array(c["sky"]) / 255)
    figure.figimage(np.array(scene), 0, 0)
    figure.text(0.04, 0.885, "DepthWizard", fontsize=46, weight="bold", color=c["ink"])
    figure.text(0.04, 0.825, "One photo from above in. Heights and a 3D flythrough out.",
                fontsize=20, color=c["muted"])
    save(figure, out / f"hero-{theme}.jpg")


def draw_comparison(tiles: list[dict], theme: str, out: Path) -> None:
    """Photo, measured height and estimated height on one colour scale."""
    c = THEMES[theme]
    figure, axes = plt.subplots(
        len(tiles), 3, figsize=(12, 4 * len(tiles) + 0.9), dpi=100, squeeze=False,
        facecolor=np.array(c["sky"]) / 255, layout="constrained",
    )
    for row, tile in zip(axes, tiles, strict=True):
        pictures = (tile["rgb"], tile["measured"], tile["estimate"])
        for axis, picture in zip(row, pictures, strict=True):
            shown = axis.imshow(picture, cmap=HEIGHT, vmin=0, vmax=25)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
        row[0].set_ylabel(f"{tile['city']}\nerror {tile['rmse']:.1f} m", color=c["muted"],
                          fontsize=13)
    for axis, title in zip(axes[0], ("Photo", "Measured height", "Estimated from the photo"),
                           strict=True):
        axis.set_title(title, color=c["ink"], fontsize=15, loc="left")
    bar = figure.colorbar(shown, ax=axes, location="bottom", shrink=0.4, aspect=40, pad=0.02,
                          extend="max")
    bar.set_label("Metres above ground", color=c["muted"], fontsize=12)
    bar.ax.tick_params(colors=c["muted"], length=0)
    bar.outline.set_visible(False)
    save(figure, out / f"comparison-{theme}.jpg")


def save(figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, facecolor=figure.get_facecolor(),
                   pil_kwargs={"quality": 86, "optimize": True})
    plt.close(figure)
    print(f"  {path} ({path.stat().st_size // 1024} KB)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Draw the README pictures.")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--scores", type=Path, default=Path("scores/test.json"),
                        help="written by scripts.evaluate. The last model in it is shown")
    parser.add_argument("--hero", help="tile at the top of the README (the middle one of New York)")
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    saved = json.loads(args.scores.read_text("utf-8"))
    scores = TileScores.from_json(list(saved["scores"].values())[-1])
    compared = middle_tiles(scores)
    hero = args.hero or next(tile for tile in compared if tile.startswith("NYC"))
    model = HeightModel.load(args.model, args.device)
    tiles = {}
    for name in dict.fromkeys([*compared, hero]):
        tile = GamusHeightDataset(args.data, [name], crop_size=None, split=saved["split"])[0]
        known = tile["mask"][0].numpy()
        measured = tile["height"][0].numpy()
        estimate = model.heights(tile["image"], tile["metres_per_pixel"]).squeeze().numpy()
        tiles[name] = {
            "city": CITIES[name.split("_")[0]], "pixel": tile["metres_per_pixel"],
            "rgb": (tile["image"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8),
            "measured": np.where(known, measured, np.nan), "estimate": estimate,
            "rmse": float(np.sqrt(np.square(estimate - measured)[known].mean())),
        }
        print(f"{name}: RMSE {tiles[name]['rmse']:.2f} m")
    for theme in THEMES:
        draw_hero(tiles[hero], theme, args.out)
        draw_comparison([tiles[name] for name in compared], theme, args.out)


if __name__ == "__main__":
    main()
