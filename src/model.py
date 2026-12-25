"""A small U-Net that predicts height above ground, in metres, for every pixel of a photo."""

import torch
import torch.nn.functional as F
from torch import nn

DOWNSAMPLING = 16  # four halvings, so inputs are padded to a multiple of this


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.GroupNorm(8, outputs),
        nn.ReLU(inplace=True),
    )


class HeightUNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.width = width
        widths = [width, width * 2, width * 4, width * 8, width * 8]
        self.down = nn.ModuleList(
            _block(inputs, outputs) for inputs, outputs in zip([3, *widths], widths, strict=False)
        )
        self.up = nn.ModuleList(
            _block(below + skip, skip)
            for below, skip in zip(widths[:0:-1], widths[-2::-1], strict=True)
        )
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - 0.5) / 0.25
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for block in self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skips.pop()], dim=1))
        # Height above ground is never negative. Softplus works in units of 10 m, which
        # keeps the last layer's numbers small.
        return 10 * F.softplus(self.head(x))


def masked_loss(prediction, height, mask) -> torch.Tensor:
    """Huber loss in metres over valid pixels: robust to the few very tall towers."""
    if not mask.any():
        return prediction.sum() * 0  # the mean over nothing would be NaN
    return F.smooth_l1_loss(prediction[mask], height[mask])


@torch.no_grad()
def predict_height(model: HeightUNet, image: torch.Tensor) -> torch.Tensor:
    """Predict one [3, H, W] photo of any size. Returns an [H, W] height map on the CPU."""
    model.eval()
    device = next(model.parameters()).device
    h, w = image.shape[-2:]
    pad = (0, -w % DOWNSAMPLING, 0, -h % DOWNSAMPLING)
    padded = F.pad(image[None].to(device), pad, mode="replicate")
    return model(padded)[0, 0, :h, :w].cpu()
