"""
Speed, memory and a sanity check of the four networks on an NVIDIA GPU, with their published weights.

    python cluster/check_gpu.py ../trial speed.json      # from code/

`right` compares what each untrained network calls near with the true heights of the validation
tiles, and `alike` with what the network of Depth Anything V1 says. A mistake in our version of a
network would show as numbers close to zero.
"""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
from src.crops import resample  # noqa: E402
from src.gamus_dataset import GamusHeightDataset  # noqa: E402
from src.networks import build, examine, parameter_groups  # noqa: E402

MODELS = Path(__file__).parents[2] / "models"
NAMES = {"depth-anything-base": "depth-anything-base", "depth-anything": "depth-anything-v2-small",
         "da3-base": "da3-base", "da3-mono-large": "da3-mono-large"}
EXTRAS = {"bins": 64, "kinds": True, "lean": True, "sees_sharpness": True}


def alike(a: torch.Tensor, b: torch.Tensor) -> float:
    """Correlation of ranks, so that only the order counts and not the scale."""
    ranks = [x.flatten().argsort().argsort().double() for x in (a, b)]
    return float(torch.corrcoef(torch.stack(ranks))[0, 1])


def speed(name: str, crop: int, batch: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    network = build(name, **EXTRAS).cuda().train()
    optimizer = torch.optim.AdamW(parameter_groups(network, 1e-4, 1e-5))
    image, sharpness = torch.rand(batch, 3, crop, crop).cuda(), torch.full((batch,), 0.5).cuda()
    for step in range(13):
        if step == 3:
            torch.cuda.synchronize()
            began = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            found = network.everything(image, sharpness)
        sum(value.mean() for value in found.values()).backward()
        optimizer.step()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    return {"photos_per_second": round(10 * batch / (time.time() - began), 1),
            "gigabytes": round(torch.cuda.max_memory_allocated() / 1e9, 1)}


def main(tiles: str, out: str) -> None:
    found = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    tiles, reference = GamusHeightDataset(tiles, crop_size=None, split="val"), []
    for name, folder in NAMES.items():
        network, scores = build(name, MODELS / folder).cuda(), []
        for number, tile in enumerate(tiles):
            side = round(tile["image"].shape[-1] * tile["metres_per_pixel"] / 0.5)
            photo = resample(tile["image"], (side, side))[:, :518, :518]
            height = resample(tile["height"], (side, side))[0, :518, :518]
            guess = examine(network, photo)["height"]
            if len(reference) <= number:
                reference.append(guess)
            scores.append({"right": round(alike(guess, height), 3),
                           "alike": round(alike(guess, reference[number]), 3)})
        found[name] = {"untrained": scores}
        del network
        for crop, batch in ((392, 16), (518, 8), (518, 16)):
            try:
                found[name][f"{crop} x {batch}"] = speed(name, crop, batch)
            except torch.OutOfMemoryError:
                found[name][f"{crop} x {batch}"] = "too large"
        print(name, json.dumps(found[name]), flush=True)
        Path(out).write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
