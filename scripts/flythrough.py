"""
Save a flight around a photo as a GIF, for slides and pages that cannot run the 3D view.

    python -m scripts.flythrough --photo roof.jpg --metres-per-pixel 0.5
    python -m scripts.flythrough --tile DC_01_25                  # measured heights of a GAMUS tile
    python -m scripts.flythrough --tile DC_01_25 --predicted      # heights from the model
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.flythrough import orbit, render_frame
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
from src.photo import read_photo
from src.pipeline import estimate
from src.weights import find_model


def save_gif(frames: list[np.ndarray], path: Path, milliseconds: int = 80) -> None:
    """One palette for all frames, so colours do not flicker."""
    sample = Image.fromarray(np.vstack(frames[:: max(1, len(frames) // 6)]))
    palette = sample.quantize(128, method=Image.Quantize.MEDIANCUT)
    images = [
        Image.fromarray(frame).quantize(palette=palette, dither=Image.Dither.NONE)
        for frame in frames
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=milliseconds, loop=0,
                   optimize=True)


def load(args) -> tuple[np.ndarray, np.ndarray, float]:
    """Colours, heights and metres per pixel of the photo or tile that was asked for."""
    def model():
        return HeightModel.load(find_model(args.model), args.device)

    if args.photo:
        result = estimate(read_photo(args.photo, args.metres_per_pixel), model())
        for note in result.notes:
            print(f"note: {note}")
        pixel = result.photo.pixel or (0.5, 0.5)
        return result.photo.rgb, np.nan_to_num(result.above_ground), sum(pixel) / 2
    tile = GamusHeightDataset(args.data, [args.tile], crop_size=None, split=args.split)[0]
    rgb = (tile["image"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    pixel = tile["metres_per_pixel"]
    if args.predicted:
        return rgb, model().heights(tile["image"], pixel).numpy(), pixel
    return rgb, np.where(tile["mask"][0], tile["height"][0], 0), pixel


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save a flight around a photo as a GIF.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--photo", type=Path, help="any photo taken from straight above")
    source.add_argument("--tile", help="GAMUS tile id, such as DC_01_25")
    parser.add_argument("--metres-per-pixel", type=float, help="ground size of a pixel of --photo")
    parser.add_argument("--predicted", action="store_true", help="use the model on --tile")
    parser.add_argument("--model", type=Path, help="your own model file")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_small"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 360), metavar=("W", "H"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    out = args.out or Path("outputs") / f"{args.tile or args.photo.stem}.gif"
    try:
        if out.suffix.lower() != ".gif":
            raise ValueError(f"the result is an animation, so its name must end in .gif: {out}")
        if args.frames < 1 or min(args.size) < 16:
            raise ValueError("give at least 1 for --frames and 16 for both sides of --size")
        rgb, height, pixel = load(args)
    except ValueError as error:  # every message for people in this project is one
        raise SystemExit(f"{error}") from error

    frames = []
    for camera in orbit(height, args.frames, pixel):
        # Draw at twice the size and shrink, to smooth the edges.
        big = render_frame(rgb, height, camera, (args.size[0] * 2, args.size[1] * 2), pixel)
        frames.append(np.array(Image.fromarray(big).resize(args.size, Image.Resampling.BOX)))
    save_gif(frames, out)
    print(f"{len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB: {out}")


if __name__ == "__main__":
    main()
