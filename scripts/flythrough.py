"""
Fly around a photo in 3D and save the flight as a GIF.

    python -m scripts.flythrough --tile DC_01_25                  # measured heights
    python -m scripts.flythrough --tile DC_01_25 --predicted      # heights from the model
    python -m scripts.flythrough --photo roof.jpg                 # any photo taken from above
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.evaluate import load_model
from src.flythrough import orbit, render_frame
from src.gamus_dataset import GamusHeightDataset
from src.metrics import pick_device
from src.model import predict_height

DATA = Path("data/gamus_small")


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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fly around a photo in 3D.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tile", help="GAMUS tile id, such as DC_01_25")
    source.add_argument("--photo", type=Path, help="any photo taken from straight above")
    parser.add_argument("--predicted", action="store_true", help="use the model on --tile")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/unet/best.pt"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--metres-per-pixel", type=float, default=0.33, help="GAMUS is 0.33")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--size", type=int, nargs=2, default=(640, 360), metavar=("W", "H"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    if args.photo:
        rgb = np.array(Image.open(args.photo).convert("RGB"))
        image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    else:
        sample = GamusHeightDataset(args.data, [args.tile], crop_size=None, split=args.split)[0]
        image = sample["image"]
        rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)

    if args.photo or args.predicted:
        model, _ = load_model(args.checkpoint, args.device)
        height = predict_height(model, image).numpy()
    else:
        height = np.where(sample["mask"][0], sample["height"][0], 0)

    frames = []
    for camera in orbit(height.shape, args.frames, args.metres_per_pixel):
        # Draw at twice the size and shrink, to smooth the edges.
        big = render_frame(rgb, height, camera, (args.size[0] * 2, args.size[1] * 2),
                           args.metres_per_pixel)
        frames.append(np.array(Image.fromarray(big).resize(args.size, Image.Resampling.BOX)))

    out = args.out or Path("outputs") / f"{args.tile or args.photo.stem}.gif"
    save_gif(frames, out)
    print(f"{len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB: {out}")


if __name__ == "__main__":
    main()
