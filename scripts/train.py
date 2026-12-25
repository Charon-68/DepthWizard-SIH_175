"""
Train the small U-Net on GAMUS tiles and keep the weights with the best validation RMSE.

    python -m scripts.train                       # about 12 minutes on an M1 MacBook Air
    python -m scripts.train --steps 200           # quick check
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from src.gamus_dataset import GamusHeightDataset
from src.metrics import HeightMetrics, pick_device
from src.model import HeightUNet, masked_loss, predict_height

DATA = Path("data/gamus_small")
NUM_CLASSES = 7


def training_heights(dataset: GamusHeightDataset) -> dict:
    """Mean height overall and per class. These are the simple guesses a model has to beat."""
    total, count = np.zeros(NUM_CLASSES), np.zeros(NUM_CLASSES)
    for i in range(len(dataset)):
        sample = dataset[i]
        keep = sample["mask"]
        classes = sample["class"][keep].numpy()
        total += np.bincount(classes, sample["height"][keep].numpy(), minlength=NUM_CLASSES)
        count += np.bincount(classes, minlength=NUM_CLASSES)
    mean = total.sum() / count.sum()
    per_class = np.divide(total, count, out=np.full(NUM_CLASSES, mean), where=count > 0)
    return {"mean": float(mean), "class_means": per_class.tolist()}


def validate(model: HeightUNet, dataset: GamusHeightDataset) -> dict:
    metrics = HeightMetrics()
    for i in range(len(dataset)):
        sample = dataset[i]
        prediction = predict_height(model, sample["image"])[None]
        metrics.update(prediction, sample["height"], sample["mask"], sample["class"])
    return metrics.compute()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the height U-Net.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=Path("runs/unet"))
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    train_set = GamusHeightDataset(
        args.data, crop_size=args.crop, random_crop=True, horizontal_flip=True, vertical_flip=True
    )
    val_set = GamusHeightDataset(args.data, crop_size=None, split="val")
    guesses = training_heights(GamusHeightDataset(args.data, crop_size=None))
    loader = DataLoader(
        train_set, args.batch,
        sampler=RandomSampler(train_set, replacement=True, num_samples=args.steps * args.batch),
    )

    model = HeightUNet(args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.steps)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{len(train_set)} training tiles, {len(val_set)} validation tiles, "
          f"{parameters / 1e6:.1f}M parameters, {args.device}")

    args.out.mkdir(parents=True, exist_ok=True)
    history, best, losses, started = [], float("inf"), [], time.time()
    for step, batch in enumerate(loader, 1):
        model.train()
        optimizer.zero_grad()
        loss = masked_loss(
            model(batch["image"].to(args.device)),
            batch["height"].to(args.device), batch["mask"].to(args.device),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())

        if step % args.validate_every and step != args.steps:
            continue
        entry = {
            "step": step, "train loss": torch.stack(losses).mean().item(),
            **validate(model, val_set), "minutes": round((time.time() - started) / 60, 2),
        }
        losses.clear()
        history.append(entry)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
        print(f"  step {step:5d}  loss {entry['train loss']:.2f}  val MAE {entry['MAE']:.2f} m  "
              f"val RMSE {entry['RMSE']:.2f} m  {entry['minutes']:.1f} min", flush=True)
        if entry["RMSE"] < best:
            best = entry["RMSE"]
            torch.save(
                {"model": model.state_dict(), "width": args.width, "step": step, **guesses},
                args.out / "best.pt",
            )
    print(f"Best validation RMSE {best:.2f} m, saved to {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
