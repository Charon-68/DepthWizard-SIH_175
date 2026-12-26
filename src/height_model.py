"""One trained model in one file: weights, network type, and the ground scale it works at."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import nn

from src.crops import resample
from src.networks import build, examine

FORMAT = "depthwizard-1"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _starts(length: int, span: int, shared: int) -> list[int]:
    """Where windows begin so that neighbours share pixels and the last one ends at the end."""
    last = max(length - span, 0)
    return sorted({*range(0, last, max(1, span - shared)), last})


class HeightModel:
    """
    network   gives metres above ground for photos whose pixels are `pixel` metres wide
    notes     how it was trained, for people
    """

    def __init__(self, network: nn.Module, pixel: float, name: str, options: dict | None = None,
                 notes: dict | None = None):
        self.network, self.pixel, self.name = network, pixel, name
        self.options, self.notes = options or {}, notes or {}

    @torch.inference_mode()
    def look(self, image: torch.Tensor, metres_per_pixel: float | tuple[float, float],
             window: int = 518, overlap: int = 126, flips: bool = False,
             tell=lambda share: None) -> dict[str, torch.Tensor]:
        """
        Everything the network can tell about a [3, H, W] photo in 0 to 1, or 0 to 255 as uint8:

        height  metres above ground, as [H, W]
        spread  how wrong that probably is, in metres, as [H, W]. Only from some networks
        lean    metres that a top lies down and across from its foot, per metre of height.
                Only from some networks

        metres_per_pixel   one number, or two when pixels are not square: down and across
        tell               is called with the share that is done, for photos that take a while

        The network sees the photo with pixels of the length it was trained on. Without that, a
        house seen from twice as far away would come out as a shed. It works through overlapping
        windows of `window` such pixels, so memory does not grow with the enlarged photo. The
        windows fade into each other, because a network is least sure at its own edges.
        """
        sides = metres_per_pixel if isinstance(metres_per_pixel, tuple) else (metres_per_pixel,) * 2
        ratios = [side / self.pixel for side in sides]  # network pixels per photo pixel
        window -= window % self.network.multiple
        shape = image.shape[-2:]
        spans = [max(1, round(window / ratio)) for ratio in ratios]
        shared = [max(1, round(overlap / ratio)) for ratio in ratios]
        places = [(top, left) for top in _starts(shape[0], spans[0], shared[0])
                  for left in _starts(shape[1], spans[1], shared[1])]
        sharpness = max(self.pixel, (sides[0] * sides[1]) ** 0.5)
        totals, weight = {}, torch.zeros(shape)
        for done, (top, left) in enumerate(places, 1):
            here = (slice(top, top + spans[0]), slice(left, left + spans[1]))
            piece = image[:, here[0], here[1]]
            if piece.dtype == torch.uint8:
                piece = piece.float() / 255
            sizes = piece.shape[-2:]
            seen = [min(window, max(1, round(n * r))) for n, r in zip(sizes, ratios, strict=True)]
            found = examine(self.network, resample(piece, tuple(seen)), flips, sharpness)
            down, across = (torch.minimum(torch.arange(1, n + 1), torch.arange(n, 0, -1))
                            .clamp(max=edge).float() for n, edge in zip(sizes, shared, strict=True))
            fade = down[:, None] * across
            for name, guess in found.items():
                if name == "lean":
                    totals[name] = totals.get(name, 0) + guess * fade.sum()
                    continue
                if tuple(seen) != tuple(sizes):
                    guess = F.interpolate(guess[None, None], size=sizes, mode="bilinear",
                                          antialias=True)[0, 0]
                totals.setdefault(name, torch.zeros(shape))[here] += guess * fade
            weight[here] += fade
            tell(done / len(places))
        return {name: total / (weight.sum() if name == "lean" else weight)
                for name, total in totals.items()}

    def heights(self, *args, **options) -> torch.Tensor:
        """Only the heights of `look`."""
        return self.look(*args, **options)["height"]

    def save(self, path: Path) -> None:
        """Half precision: half the download, and the heights change by about a centimetre."""
        weights = {name: value.detach().cpu().half().contiguous() if value.is_floating_point()
                   else value.detach().cpu() for name, value in self.network.state_dict().items()}
        about = {"format": FORMAT, "network": self.name, "options": json.dumps(self.options),
                 "metres_per_pixel": repr(self.pixel), "notes": json.dumps(self.notes)}
        save_file(weights, path, metadata=about)

    @classmethod
    def load(cls, path: Path, device: torch.device | str) -> "HeightModel":
        """A safetensors file holds numbers only, so loading one can never run foreign code."""
        try:
            with safe_open(path, "pt") as file:
                about = file.metadata() or {}
                weights = {name: file.get_tensor(name) for name in file.keys()}  # noqa: SIM118
        except SafetensorError as error:
            raise ValueError(f"{path} is not a DepthWizard model, or is damaged") from error
        if about.get("format") != FORMAT:
            raise ValueError(f"{path} is not a DepthWizard model of format {FORMAT}")
        options = json.loads(about["options"])
        options.pop("pretrained", None)  # a model file may not name another file to load
        network = build(about["network"], **options)
        if not all(value.isfinite().all() for value in weights.values()):
            raise ValueError(f"{path} is damaged: some of its weights are not numbers")
        try:
            network.load_state_dict({name: value.float() if value.is_floating_point() else value
                                     for name, value in weights.items()})
        except RuntimeError as error:
            raise ValueError(f"{path} is damaged: its weights do not fit the network") from error
        return cls(network.to(device).eval(), float(about["metres_per_pixel"]), about["network"],
                   options, json.loads(about["notes"]))
