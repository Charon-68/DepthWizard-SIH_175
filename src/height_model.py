"""One trained model in one file: weights, network type, and the ground scale it works at."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import nn

from src.crops import resample
from src.networks import build, predict

FORMAT = "depthwizard-1"


class HeightModel:
    """
    network   gives metres above ground for photos whose pixels are `pixel` metres wide
    notes     how it was trained, for people
    """

    def __init__(self, network: nn.Module, pixel: float, name: str, options: dict | None = None,
                 notes: dict | None = None):
        self.network, self.pixel, self.name = network, pixel, name
        self.options, self.notes = options or {}, notes or {}

    def heights(self, image: torch.Tensor, metres_per_pixel: float | tuple[float, float],
                **how) -> torch.Tensor:
        """
        Heights in metres for a [3, H, W] photo in 0 to 1, as [H, W].

        `metres_per_pixel` is one number, or two when pixels are not square: down and across.

        The photo is resized so that its pixels mean the length the network was trained on.
        Without that, a house seen from twice as far away would come out as a shed.
        """
        rows, columns = image.shape[-2:]
        down, across = metres_per_pixel if isinstance(metres_per_pixel, tuple) \
            else (metres_per_pixel,) * 2
        size = (max(1, round(rows * down / self.pixel)),
                max(1, round(columns * across / self.pixel)))
        height = predict(self.network, resample(image, size), **how)
        if size == (rows, columns):
            return height
        return F.interpolate(height[None, None], size=(rows, columns), mode="bilinear",
                             antialias=True)[0, 0]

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
        network = build(about["network"], **options)
        network.load_state_dict({name: value.float() if value.is_floating_point() else value
                                 for name, value in weights.items()})
        return cls(network.to(device).eval(), float(about["metres_per_pixel"]), about["network"],
                   options, json.loads(about["notes"]))
