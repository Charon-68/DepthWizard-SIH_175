"""
What is the training worth? Two simple methods, scored like our own networks, on validation only.

    python -m scripts.evaluate_simple --pretrained models/Depth-Anything-V2-Small-hf \
        --model runs/v2/model.safetensors

  untouched depth network   Depth Anything V2 Small as it was published. It tells what is nearer, in
                            no unit. One scale and one offset for all photos, fitted on our
                            training tiles, turn that into metres.
  its best case             the same, with scale and offset fitted to the true heights of each
                            tile. Nobody has those for a new photo. It shows the most that this
                            network could reach with a perfect scale.
  colour and texture        a weighted sum of colours and of how rough the photo is around each
                            pixel, fitted on the same training tiles. No network at all.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Subset

from scripts import evaluate, evaluate_scenes
from src.crops import resample
from src.gamus_dataset import GamusHeightDataset
from src.height_model import HeightModel, _starts, pick_device
from src.networks import _standardise
from src.scores import TileScores

UNTOUCHED, BEST_CASE = "untouched depth network", "its best case"
COLOUR = "colour and texture"
WINDOW = 518
PIXELS = (0.25, 0.5, 1.0)  # metres: each method gets the one that fits the training tiles best


class UntouchedDepth(nn.Module):
    multiple = 14

    def __init__(self, folder: Path):
        from transformers import DepthAnythingForDepthEstimation

        super().__init__()
        self.network = DepthAnythingForDepthEstimation.from_pretrained(folder, use_kernels=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(pixel_values=_standardise(image)).predicted_depth[:, None]


class ColourAndTexture(nn.Module):
    """Colour, its average and its roughness around each pixel, and the squares of all these."""

    multiple = 1
    around = (3, 9, 27, 81)  # pixels

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        red, green, blue = image.split(1, 1)
        grey = image.mean(1, keepdim=True)
        found = [image, 2 * green - red - blue]
        for size in self.around:
            mean, square = (F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)
                            for x in (torch.cat([image, grey], 1), grey.square()))
            found += [mean[:, :3], (square - mean[:, 3:].square()).clamp(min=0).sqrt()]
        found = torch.cat(found, 1)
        return torch.cat([found, found.square()], 1)


class SimpleHeight(nn.Module):
    """A weighted sum of what `features` sees, in metres above ground."""

    def __init__(self, features: nn.Module):
        super().__init__()
        self.features, self.multiple = features, features.multiple
        self.set(torch.ones(1), torch.zeros(()))

    def set(self, weights: torch.Tensor, offset: torch.Tensor) -> None:
        self.weights, self.offset = (nn.Parameter(value.float(), requires_grad=False)
                                     for value in (weights, offset))

    def raw(self, image: torch.Tensor) -> torch.Tensor:
        seen = self.features(image)
        return (seen * self.weights[:, None, None]).sum(1, keepdim=True) + self.offset

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.raw(image).clamp(min=0)


def solve(products: torch.Tensor, ridge: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Least squares from the summed products of all columns (features, 1, height).
    Returns weights, offset and the RMSE that is left.
    """
    n = len(products) - 2
    count = products[n, n]
    middle = products[:, n] / count
    spread = products / count - middle[:, None] * middle[None]
    size = spread.diagonal()[:n].clamp(min=1e-12).sqrt()
    table = spread[:n, :n] / size[:, None] / size[None] + ridge * torch.eye(n, dtype=size.dtype)
    weights = torch.linalg.solve(table, spread[:n, -1] / size) / size
    left = spread[-1, -1] - 2 * weights @ spread[:n, -1] + weights @ spread[:n, :n] @ weights
    return weights, middle[-1] - weights @ middle[:n], float(left.clamp(min=0)) ** 0.5


def products_of(seen: torch.Tensor, height: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """`seen` is [K, H, W]. Double precision, because millions of pixels are summed."""
    columns = torch.cat([seen, torch.ones_like(height)[None], height[None]])[:, mask]
    columns = columns.double()
    return columns @ columns.T


@torch.inference_mode()
def fit(simple: SimpleHeight, tiles, pixel: float, device="cpu") -> HeightModel:
    simple.to(device).eval()
    total = 0
    for i in range(len(tiles)):
        tile = tiles[i]
        size = [max(simple.multiple, round(n * tile["metres_per_pixel"] / pixel)
                    // simple.multiple * simple.multiple) for n in tile["image"].shape[-2:]]
        height, mask = (F.interpolate(tile[name][None].float(), size=size,
                                      mode="nearest-exact")[0, 0] for name in ("height", "mask"))
        photo = resample(tile["image"], size)
        window = WINDOW // simple.multiple * simple.multiple  # as in HeightModel.look
        for top in _starts(size[0], window, 0):
            for left in _starts(size[1], window, 0):
                here = (slice(top, top + window), slice(left, left + window))
                seen = simple.features(photo[None, :, *here].to(device))[0].float().cpu()
                total = total + products_of(seen, height[here], mask[here] > 0.5)
    weights, offset, left = solve(total)
    simple.set(weights, offset)
    simple.to(device)
    return HeightModel(simple, pixel, "simple", notes={"RMSE on the training tiles": left})


class FittedToTruth:
    """The same method, if someone told it the best scale and offset of every single tile."""

    def __init__(self, model: HeightModel):
        self.raw = HeightModel(_Raw(model.network), model.pixel, "raw")

    def heights_with_answer(self, image, pixel, height, mask) -> torch.Tensor:
        seen = self.raw.heights(image, pixel)
        weights, offset, _ = solve(products_of(seen[None], height, mask))
        return (seen * weights.float() + offset.float()).clamp(min=0)


class _Raw(nn.Module):
    def __init__(self, simple: SimpleHeight):
        super().__init__()
        self.simple, self.multiple = simple, simple.multiple

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.simple.raw(image)


def best_fit(features: nn.Module, tiles, device) -> HeightModel:
    models = [fit(SimpleHeight(features), tiles, pixel, device) for pixel in PIXELS]
    best = min(models, key=lambda model: model.notes["RMSE on the training tiles"])
    print("  error left on the training tiles: " + ", ".join(
        f"{model.pixel} m {model.notes['RMSE on the training tiles']:.2f}" for model in models),
          flush=True)
    return best


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Score two simple methods on validation.")
    parser.add_argument("--pretrained", type=Path, required=True,
                        help="folder of the published Depth Anything V2 Small")
    parser.add_argument("--model", type=Path, required=True, help="our network, for comparison")
    parser.add_argument("--data", type=Path, default=Path("data/gamus_v2"))
    parser.add_argument("--scenes", type=Path, default=Path("data/scenes"))
    parser.add_argument("--every", type=int, default=8, help="fit on every n-th training tile")
    parser.add_argument("--out", type=Path, default=Path("scores"), help="folder")
    parser.add_argument("--device", type=torch.device, default=pick_device())
    args = parser.parse_args(argv)
    files = args.out / "simple_tiles_val.json", args.out / "simple_scenes_val.json"
    if any(path.exists() for path in files):
        raise SystemExit(f"{args.out} already holds these scores")

    tiles = GamusHeightDataset(args.data, crop_size=None, split="train")
    tiles = Subset(tiles, range(0, len(tiles), args.every))
    models = {}
    for name, features in ((COLOUR, ColourAndTexture()),
                           (UNTOUCHED, UntouchedDepth(args.pretrained))):
        print(f"{name}, fitted on {len(tiles)} tiles", flush=True)
        models[name] = best_fit(features, tiles, args.device)
    ours = args.model.parent.name if args.model.stem == "model" else args.model.stem
    models[ours] = HeightModel.load(args.model, args.device)

    scores, _ = evaluate.score(args.data, "val", models)
    best, held = FittedToTruth(models[UNTOUCHED]), TileScores()
    val = GamusHeightDataset(args.data, crop_size=None, split="val")
    for i in range(len(val)):
        tile = val[i]
        guess = best.heights_with_answer(tile["image"], tile["metres_per_pixel"],
                                         tile["height"][0], tile["mask"][0])
        held.add(tile["sample_id"], guess, tile["height"], tile["mask"], tile["class"])
    scores = {name: s for name, s in scores.items() if name != ours} | {
        BEST_CASE: held, ours: scores[ours]}
    folders = [path.parent for path in sorted(args.scenes.glob("*/scene.json"))
               if json.loads(path.read_text(encoding="utf-8"))["request"]["split"] == "val"]
    by_scene = evaluate_scenes.score(folders, models)

    args.out.mkdir(parents=True, exist_ok=True)
    files[0].write_text(json.dumps({
        "split": "val", "models": {name: model.notes for name, model in models.items()},
        "scores": {name: s.to_json() for name, s in scores.items()}, "coarser": {}}))
    files[1].write_text(json.dumps({"split": "val"} | {
        question: {name: s.to_json() for name, s in part.items()}
        for question, part in by_scene.items()}))
    evaluate.show("val", scores, {})
    print()
    evaluate_scenes.show("val", by_scene)


if __name__ == "__main__":
    main()
