"""
Train a height network. Stop it at any time: the same command goes on where it stopped.

    python -m scripts.train --network depth-anything --pretrained weights/depth-anything
    python -m scripts.train --network unet --steps 200 --crop 128        # quick check, no download

The weights that are kept are a running average over the last steps, scored on the validation
tiles once at the end. No checkpoint is picked by its score, so the score is not a lucky one.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.crops import RandomCrops
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, pick_device
from src.networks import NETWORKS, build, parameter_groups
from src.scores import TileScores

# Settings that may differ when a run is resumed: they do not change what is learned.
FREE = {"out", "device", "workers", "stop_after", "save_every", "minutes", "pieces"}


def height_loss(guess, height, mask, delta: float) -> torch.Tensor:
    """
    Huber loss in metres. Errors under `delta` count squared, larger ones in proportion.

    With a small delta an unsure network gives the middle guess, which is low for tall things.
    With a large one it gives the average, which is what RMSE rewards.
    """
    if not mask.any():
        return guess.sum() * 0  # the mean over nothing would be NaN
    return F.huber_loss(guess[mask], height[mask], delta=delta)


def slope_loss(guess, height, mask, scales: int = 3) -> torch.Tensor:
    """Compare the steps between neighbours at three distances, so that walls stay steep."""
    total = guess.sum() * 0
    for scale in range(scales):
        step = 2 ** scale
        error = torch.where(mask, guess - height, 0)
        for axis in (-1, -2):
            size = error.shape[axis] - step
            ahead, behind = error.narrow(axis, step, size), error.narrow(axis, 0, size)
            both = mask.narrow(axis, step, size) & mask.narrow(axis, 0, size)
            if both.any():
                total = total + (ahead - behind)[both].abs().mean()
    return total / (2 * scales)


def learning_rate(step: int, steps: int, warmup: float = 0.05) -> float:
    """The share of the full rate at a step: a short rise, then half a cosine down to zero."""
    rise = max(1, round(steps * warmup))
    if step < rise:
        return (step + 1) / rise
    return 0.5 * (1 + math.cos(math.pi * (step - rise) / max(1, steps - rise)))


def score(model: HeightModel, tiles: GamusHeightDataset, every: int = 1) -> TileScores:
    scores = TileScores()
    for i in range(0, len(tiles), every):
        tile = tiles[i]
        height = model.heights(tile["image"], tile["metres_per_pixel"])
        scores.add(tile["sample_id"], height, tile["height"], tile["mask"], tile["class"])
    return scores


def options(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a height network.")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--out", type=Path, default=Path("runs/v2"))
    parser.add_argument("--network", choices=NETWORKS, default="depth-anything")
    parser.add_argument("--pretrained", type=Path, help="folder with the encoder's weights")
    parser.add_argument("--width", type=int, default=16, help="only for --network unet")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--pieces", type=int, default=1,
                        help="work through each batch in this many parts, to save memory")
    parser.add_argument("--crop", type=int, default=252, help="pixels, 16 or 32 or 14 times n")
    parser.add_argument("--pixel", type=float, default=0.5, help="metres per pixel")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--pretrained-lr", type=float, default=2e-5)
    parser.add_argument("--delta", type=float, default=1.0, help="see height_loss")
    parser.add_argument("--slope", type=float, default=0.0, help="weight of slope_loss")
    parser.add_argument("--tall", type=float, default=0.0, help="see RandomCrops")
    parser.add_argument("--blur", type=float, default=0.3, help="see RandomCrops")
    parser.add_argument("--zoom", type=float, default=1.2, help="see RandomCrops")
    parser.add_argument("--no-recolour", action="store_true")
    parser.add_argument("--average", type=float, default=0.999, help="how slowly weights average")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validate-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--minutes", type=float, default=60, help="stop and save after this long")
    parser.add_argument("--stop-after", type=int, help="stop and save at this step")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=torch.device, default=pick_device())
    return parser.parse_args(argv)


def check_same(saved: dict, now: dict) -> None:
    changed = [f"{name}: {saved.get(name)} -> {value}" for name, value in now.items()
               if saved.get(name) != value]
    if changed:
        raise SystemExit("This folder holds an unfinished run with other settings ("
                         + ", ".join(changed) + "). Use the same settings or another --out.")


def main(argv=None):
    args = options(argv)
    if (args.out / "model.safetensors").exists():
        raise SystemExit(f"{args.out} holds a finished run. Choose another folder with --out.")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                if k not in FREE}
    torch.manual_seed(args.seed)
    choices = {"width": args.width} if args.network == "unet" else {}
    network = build(args.network, args.pretrained, **choices)
    if args.crop % network.multiple:
        raise SystemExit(f"--crop must be a multiple of {network.multiple} for {args.network}")
    if args.pieces > 1 and any(isinstance(m, torch.nn.BatchNorm2d) for m in network.modules()):
        raise SystemExit(f"--pieces would change what {args.network} learns, because it averages "
                         "over the photos of a batch. Use a smaller --batch")
    network.to(args.device)
    average = copy.deepcopy(network).eval()
    groups = parameter_groups(network, args.lr, args.pretrained_lr)
    rates = [group["lr"] for group in groups]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

    crops = RandomCrops(args.data, args.crop, args.pixel, args.steps * args.batch, args.seed,
                        zoom=args.zoom, tall=args.tall, blur=args.blur,
                        recolour=not args.no_recolour)
    val_tiles = GamusHeightDataset(args.data, crop_size=None, split="val")
    args.out.mkdir(parents=True, exist_ok=True)
    unfinished = args.out / "unfinished.pt"
    start, history, spent = 0, [], 0.0
    if unfinished.exists():
        saved = torch.load(unfinished, map_location="cpu", weights_only=True)
        check_same(saved["settings"], settings)
        network.load_state_dict(saved["network"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        start, history, spent = saved["step"], saved["history"], saved["seconds"]
        print(f"Going on from step {start}")

    parameters = sum(p.numel() for p in network.parameters() if p.requires_grad)
    print(f"{args.network}, {parameters / 1e6:.1f}M parameters, {args.device}. "
          f"{len(crops.tiles)} training and {len(val_tiles)} validation tiles", flush=True)
    model = HeightModel(average, args.pixel, args.network, choices,
                        {**settings, "training_tiles": len(crops.tiles)})
    loader = DataLoader(Subset(crops, range(start * args.batch, len(crops))), args.batch,
                        num_workers=args.workers, persistent_workers=args.workers > 0)

    began, losses = time.time(), []
    network.train()
    for step, batch in enumerate(loader, start + 1):
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * learning_rate(step - 1, args.steps)
        optimizer.zero_grad()
        loss = 0
        for piece in torch.arange(len(batch["mask"])).chunk(args.pieces):
            image, height, mask = (batch[k][piece].to(args.device)
                                   for k in ("image", "height", "mask"))
            guess = network(image)
            part = height_loss(guess, height, mask, args.delta)
            if args.slope:
                part = part + args.slope * slope_loss(guess, height, mask)
            part = part * (batch["mask"][piece].sum() / batch["mask"].sum().clamp(min=1)).item()
            part.backward()
            loss = loss + part.detach()
        # Usual sizes are about 25 x delta. A lower limit would cut every step, and with it the
        # batches with tall buildings.
        torch.nn.utils.clip_grad_norm_(network.parameters(), 100 * args.delta)
        optimizer.step()
        with torch.no_grad():
            keep = min(args.average, step / (step + 10))  # forget the untrained start quickly
            for slow, fast in zip(average.state_dict().values(), network.state_dict().values(),
                                  strict=True):
                if slow.is_floating_point():
                    slow.lerp_(fast, 1 - keep)
                else:
                    slow.copy_(fast)
        losses.append(loss)

        minutes = (spent + time.time() - began) / 60
        late = time.time() - began > args.minutes * 60  # counted anew each time it goes on
        stop = step < args.steps and (step == args.stop_after or late)
        if step % args.validate_every == 0 and step < args.steps:
            entry = {"step": step, "loss": torch.stack(losses).mean().item(),
                     **score(model, val_tiles, every=4).summary()["all"], "minutes": minutes}
            losses.clear()
            history.append(entry)
            print(f"  step {step:5d}  loss {entry['loss']:.3f}  RMSE {entry['RMSE']:.2f} m on "
                  f"every 4th validation tile  {minutes:.1f} min", flush=True)
        if stop or (step % args.save_every == 0 and step < args.steps):
            torch.save({"network": network.state_dict(), "average": average.state_dict(),
                        "optimizer": optimizer.state_dict(), "step": step, "history": history,
                        "settings": settings, "seconds": minutes * 60},
                       unfinished.with_suffix(".tmp"))
            unfinished.with_suffix(".tmp").replace(unfinished)
        if stop:
            raise SystemExit(f"Stopped at step {step} of {args.steps} after {minutes:.0f} min. "
                             "Run the same command again to go on.")

    minutes = (spent + time.time() - began) / 60
    scores = score(model, val_tiles)
    summary = scores.summary()["all"]
    history.append({"step": args.steps, "loss": torch.stack(losses).mean().item() if losses
                    else None, **summary, "minutes": minutes})
    model.notes |= {"validation": summary, "minutes": round(minutes, 1)}
    model.save(args.out / "model.safetensors")
    (args.out / "history.json").write_text(json.dumps(history, indent=1))
    (args.out / "val_scores.json").write_text(json.dumps(scores.to_json()))
    unfinished.unlink(missing_ok=True)
    for place in (None, *scores.places()):
        groups = scores.summary(place)
        print(f"  {place or 'all':5}" + "".join(
            f"  {name} {groups[name]['RMSE']:.2f}" for name in groups
            if groups[name]["RMSE"] is not None))
    print(f"RMSE {summary['RMSE']:.2f} m, MAE {summary['MAE']:.2f} m on {len(val_tiles)} "
          f"validation tiles after {minutes:.0f} min. Saved to {args.out / 'model.safetensors'}")
    return summary


if __name__ == "__main__":
    main()
