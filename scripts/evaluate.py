"""
Score a trained model on tiles it has never seen, next to two simple guesses.

    python -m scripts.evaluate --checkpoint runs/unet/best.pt
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from src.gamus_dataset import GamusHeightDataset
from src.metrics import HeightMetrics, pick_device
from src.model import HeightUNet, predict_height

DATA = Path("data/gamus_small")
UNET, CONSTANT, BY_CLASS = "U-Net", "Same height everywhere", "Average height of the true class"


def load_model(checkpoint: Path, device: torch.device) -> tuple[HeightUNet, dict]:
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = HeightUNet(saved["width"])
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score a trained height model.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/unet/best.pt"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    model, saved = load_model(args.checkpoint, args.device)
    dataset = GamusHeightDataset(args.data, crop_size=None, split=args.split)
    class_means = torch.tensor(saved["class_means"])

    scores = defaultdict(HeightMetrics)
    by_city = defaultdict(HeightMetrics)
    for i in range(len(dataset)):
        sample = dataset[i]
        height, mask, classes = sample["height"], sample["mask"], sample["class"]
        prediction = predict_height(model, sample["image"])[None]
        scores[UNET].update(prediction, height, mask, classes)
        scores[CONSTANT].update(torch.full_like(height, saved["mean"]), height, mask, classes)
        scores[BY_CLASS].update(class_means[classes].float(), height, mask, classes)
        by_city[sample["sample_id"].split("_")[0]].update(prediction, height, mask, classes)

    results = {name: score.compute() for name, score in scores.items()}
    print(f"{args.split}: {len(dataset)} tiles. Errors in metres, lower is better.\n")
    columns = list(results[UNET])
    print(f"{'':34}" + "".join(f"{column:>16}" for column in columns))
    for name in (CONSTANT, BY_CLASS, UNET):
        print(f"{name:34}" + "".join(f"{results[name][column]:16.2f}" for column in columns))
    for city, score in sorted(by_city.items()):
        results[f"{UNET} {city}"] = score.compute()
        print(f"  {UNET + ', ' + city + ' only':32}"
              + "".join(f"{results[f'{UNET} {city}'][column]:16.2f}" for column in columns))

    out = args.checkpoint.parent / f"{args.split}_metrics.json"
    out.write_text(json.dumps({"tiles": len(dataset), **results}, indent=1))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
