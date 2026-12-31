"""
Is the network as unsure as it is wrong?

    python -m scripts.evaluate_spread runs/final/model.safetensors --data data/training

The spread is trained so that the errors follow a Laplace curve of that width. If it is right, 63%
of the errors are smaller than the spread, and where the spread is larger the errors are too.
Only for tiles that may be looked at more than once, so not for the test tiles.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device

EXPECTED = 0.632  # 1 - 1/e, the share of a Laplace curve inside its width
STEPS = (0, 0.5, 1, 2, 4, 8, 16)  # metres of spread at which a new row begins


def summary(sums: torch.Tensor) -> dict:
    """`sums` has a row for each step: pixels, errors inside, sum of errors, sum of spreads."""
    pixels, inside, error, spread = sums.sum(0).tolist()
    rows = [{"from": start, "share": n / pixels, "inside": i / n, "error": e / n, "spread": s / n}
            for start, (n, i, e, s) in zip(STEPS, sums.tolist(), strict=True) if n]
    return {"pixels": int(pixels), "inside": inside / pixels, "error": error / pixels,
            "spread": spread / pixels, "steps": rows}


def score(data: Path, split: str, model) -> dict[str, dict]:
    tiles = GamusHeightDataset(data, crop_size=None, split=split)
    sums = defaultdict(lambda: torch.zeros(len(STEPS), 4, dtype=torch.double))
    starts = torch.tensor(STEPS[1:], dtype=torch.float32)
    for i in range(len(tiles)):
        tile = tiles[i]
        found = model.look(tile["image"], tile["metres_per_pixel"])
        if "spread" not in found:
            raise SystemExit("This network does not say how sure it is. Train that with "
                             "python -m scripts.train --only-spread")
        height, mask = tile["height"].squeeze(0), tile["mask"].squeeze(0)
        spread = found["spread"][mask]
        error = (found["height"][mask] - height[mask]).abs()
        step = torch.bucketize(spread, starts, right=True)
        values = (torch.ones_like(error), (error <= spread).float(), error, spread)
        table = torch.stack([torch.bincount(step, v.double(), minlength=len(STEPS))
                             for v in values], 1)
        for place in ("all", tile["sample_id"].split("_")[0]):
            sums[place] += table
        print(f"\r{i + 1}/{len(tiles)} tiles", end="", flush=True)
    print("\r", end="")
    return {place: summary(table) for place, table in sums.items() if table[:, 0].sum()}


def show(found: dict[str, dict]) -> None:
    print(f"Errors smaller than the stated spread. {EXPECTED:.0%} would be right.")
    print(f"{'':10}{'inside':>10}{'mean error':>14}{'mean spread':>14}")
    for place, row in found.items():
        print(f"{place:10}{row['inside']:>10.0%}{row['error']:>12.2f} m{row['spread']:>12.2f} m")
    print(f"\n{'spread from':12}{'of pixels':>10}{'inside':>10}{'mean error':>14}"
          f"{'mean spread':>14}")
    for row in found["all"]["steps"]:
        print(f"{row['from']:>9} m {row['share']:>11.0%}{row['inside']:>10.0%}"
              f"{row['error']:>12.2f} m{row['spread']:>12.2f} m")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Check the stated uncertainty.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--out", type=Path, help="where to keep the result")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    found = score(args.data, args.split, HeightModel.load(args.model, args.device))
    if args.out:
        args.out.write_text(json.dumps(found, indent=1), "utf-8")
    show(found)


if __name__ == "__main__":
    main()
