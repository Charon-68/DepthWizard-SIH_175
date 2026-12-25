"""
The networks that can predict height above ground.

    unet             the small network this project started with, trained from scratch
    resnet34         a U-Net on a ResNet-34 that already knows ordinary photos (timm, Apache-2.0)
    depth-anything   Depth Anything V2 Small, a depth model for ordinary photos (Apache-2.0),
                     with its last step changed to give metres above ground

All take RGB in 0 to 1 and return metres.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.model import HeightUNet

NETWORKS = ("unet", "resnet34", "depth-anything")
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, used by both encoders


def _standardise(image: torch.Tensor) -> torch.Tensor:
    mean, spread = (image.new_tensor(v)[:, None, None] for v in (MEAN, SPREAD))
    return (image - mean) / spread


class PlainUNet(HeightUNet):
    multiple = 16

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return []


def _decoder_block(inputs: int, outputs: int) -> nn.Sequential:
    """
    Normalised with averages learned in training. The group normalisation of the small U-Net
    takes them from the whole photo, so a tower in one corner changes heights in all others.
    """
    layers = []
    for channels in (inputs, outputs):
        layers += [nn.Conv2d(channels, outputs, 3, padding=1, bias=False),
                   nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class ResNetUNet(nn.Module):
    multiple = 32

    def __init__(self, pretrained: Path | None = None, widths=(192, 128, 64, 48, 32)):
        import timm  # only needed for this network

        super().__init__()
        weights = {"pretrained": True, "pretrained_cfg_overlay": {
            "file": str(Path(pretrained) / "model.safetensors")}} if pretrained else {}
        self.encoder = timm.create_model("resnet34.a1_in1k", features_only=True, **weights)
        channels = self.encoder.feature_info.channels()[::-1]
        self.up = nn.ModuleList()
        below = channels[0]
        for skip, width in zip((*channels[1:], 0), widths, strict=True):
            self.up.append(_decoder_block(below + skip, width))
            below = width
        self.head = nn.Conv2d(below, 1, 3, padding=1)

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return list(self.encoder.parameters())

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        *skips, x = self.encoder(_standardise(image))
        for block in self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = block(torch.cat([x, skips.pop()], 1) if skips else x)
        return 10 * F.softplus(self.head(x))


class DepthAnythingHeight(nn.Module):
    """
    Depth Anything predicts how near things are. From above, near means tall, so its answer is
    already close to a height. Only the scale is missing, and that is learned here.
    """

    multiple = 14

    def __init__(self, pretrained: Path | None = None, scale: float = 5.0):
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

        super().__init__()
        if pretrained:
            self.network = DepthAnythingForDepthEstimation.from_pretrained(pretrained)
        else:  # the shape of the Small model; the weights come from a trained file
            self.network = DepthAnythingForDepthEstimation(DepthAnythingConfig(
                backbone_config={
                    "model_type": "dinov2", "hidden_size": 384, "num_attention_heads": 6,
                    "image_size": 518, "patch_size": 14, "out_indices": [3, 6, 9, 12],
                    "apply_layernorm": True, "reshape_hidden_states": False},
                reassemble_hidden_size=384, neck_hidden_sizes=[48, 96, 192, 384],
                fusion_hidden_size=64, head_hidden_size=32))
        # Two parts of the original network never take part in this answer.
        self.network.backbone.embeddings.mask_token.requires_grad_(False)
        self.network.neck.fusion_stage.layers[0].residual_layer1.requires_grad_(False)
        self.scale = scale

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.network.backbone.parameters() if p.requires_grad]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        rows, columns = (side // self.multiple for side in image.shape[-2:])
        net, head = self.network, self.network.head
        features = net.backbone(_standardise(image)).feature_maps
        x = net.neck(features, rows, columns)[head.head_in_index]
        x = F.interpolate(head.conv1(x), size=image.shape[-2:], mode="bilinear",
                          align_corners=True)
        return self.scale * F.softplus(head.conv3(F.relu(head.conv2(x))))


def build(name: str, pretrained: Path | None = None, **options) -> nn.Module:
    """`pretrained` is a folder with the encoder's starting weights. Trained files need none."""
    if name == "unet":
        return PlainUNet(**options)
    if name == "resnet34":
        return ResNetUNet(pretrained, **options)
    if name == "depth-anything":
        return DepthAnythingHeight(pretrained, **options)
    raise ValueError(f"unknown network {name!r}. Choose from: {', '.join(NETWORKS)}")


def parameter_groups(network: nn.Module, lr: float, pretrained_lr: float) -> list[dict]:
    """Parts that already know something change slowly, so that they do not forget it."""
    slow = {id(p) for p in network.pretrained_parameters()}
    learn = [p for p in network.parameters() if p.requires_grad]
    groups = [{"params": [p for p in learn if id(p) not in slow], "lr": lr},
              {"params": [p for p in learn if id(p) in slow], "lr": pretrained_lr}]
    return [group for group in groups if group["params"]]


@torch.inference_mode()
def predict(network: nn.Module, image: torch.Tensor, flips: bool = False) -> torch.Tensor:
    """Heights for one [3, H, W] photo that fits in memory, as [H, W] on the CPU."""
    network.eval()
    height, width = image.shape[-2:]
    pad = (0, -width % network.multiple, 0, -height % network.multiple)
    image = F.pad(image[None], pad, mode="replicate").to(next(network.parameters()).device)
    guess = network(image)
    if flips:
        guess = (guess + network(image.flip(-1)).flip(-1)) / 2
    return guess[0, 0, :height, :width].float().cpu()
