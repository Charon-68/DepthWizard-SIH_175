"""
The networks that can predict height above ground.

    unet             the small network this project started with, trained from scratch
    resnet34         a U-Net on a ResNet-34 that already knows ordinary photos (timm, Apache-2.0)
    depth-anything   Depth Anything V2 Small, a depth model for ordinary photos (Apache-2.0),
                     with its last step changed to give metres above ground
    depth-anything-base   the larger Depth Anything V1 Base (Apache-2.0)
    da3-base              Depth Anything 3 Base (Apache-2.0)
    da3-mono-large        Depth Anything 3 Mono-Large, the largest one (Apache-2.0)

All take RGB in 0 to 1 and return metres.
"""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src import da3
from src.model import HeightUNet

# hidden: numbers per patch. taken: the blocks whose answers are used, counted from 1.
# neck, fusion: channels of the part that turns patches back into a picture.
SHAPES = {
    "depth-anything": {"hidden": 384, "heads": 6, "layers": 12, "taken": (3, 6, 9, 12),
                       "neck": (48, 96, 192, 384), "fusion": 64},
    "depth-anything-base": {"hidden": 768, "heads": 12, "layers": 12, "taken": (9, 10, 11, 12),
                            "neck": (96, 192, 384, 768), "fusion": 128},
    "da3-base": {"hidden": 768, "heads": 12, "layers": 12, "taken": (6, 8, 10, 12),
                 "neck": (96, 192, 384, 768), "fusion": 128, "alternates_from": 4},
    "da3-mono-large": {"hidden": 1024, "heads": 16, "layers": 24, "taken": (5, 12, 18, 24),
                       "neck": (256, 512, 1024, 1024), "fusion": 256},
}
NETWORKS = ("unet", "resnet34", *SHAPES)
TALLEST = 300.0  # metres, the last of the height steps
SHARPEST = 0.5  # metres per pixel, where `sharpness` counts as zero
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


def height_steps(count: int) -> torch.Tensor:
    """Heights from 0 to TALLEST: centimetres apart near the ground, many metres at the top."""
    return 2 * torch.sinh(torch.linspace(0, math.asinh(TALLEST / 2), count))


def nearest_steps(height: torch.Tensor, steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The number of the step above each height, and how close it is to that one, 0 to 1."""
    height = height.clamp(0, float(steps[-1]))
    above = torch.searchsorted(steps, height.contiguous()).clamp(1, len(steps) - 1)
    low, high = steps[above - 1], steps[above]
    return above, ((height - low) / (high - low)).clamp(0, 1)


def steps_share(height: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    """Split each height of [B, 1, H, W] between its two nearest steps: [B, steps, H, W]."""
    above, upper = nearest_steps(height, steps)
    share = height.new_zeros(len(height), len(steps), *height.shape[2:])
    return share.scatter_(1, above - 1, 1 - upper).scatter_(1, above, upper)


class DepthAnythingHeight(nn.Module):
    """
    Depth Anything predicts how near things are. From above, near means tall, so its answer is
    already close to a height. Only the scale is missing, and that is learned here.

    Extras, all off unless asked for:
    bins            choose between this many height steps and average them by how likely each is.
                    One number per pixel drifts to the middle, which is too low for tall things
    kinds           also tell ground, building and tree apart
    lean            also tell how far and which way tall things lean (see src/crops.py)
    spread          also tell how wrong the height probably is, in metres
    sees_sharpness  is told how much detail the photo has, in metres per pixel
    """

    multiple = 14

    def __init__(self, pretrained: Path | None = None, name: str = "depth-anything",
                 scale: float = 5.0, bins: int = 0, kinds: bool = False, lean: bool = False,
                 spread: bool = False, sees_sharpness: bool = False):
        super().__init__()
        self.shape, self.scale, self.sees_sharpness = SHAPES[name], scale, sees_sharpness
        self.alternates = "alternates_from" in self.shape
        if pretrained and not name.startswith("da3-"):
            from transformers import DepthAnythingForDepthEstimation

            self.network = DepthAnythingForDepthEstimation.from_pretrained(
                pretrained, use_kernels=False)  # or the library fetches code to run
        else:  # the weights come from a trained file, or from below
            self.network = self._empty()
        if pretrained and name.startswith("da3-"):
            from safetensors.torch import load_file

            weights = da3.rename(load_file(Path(pretrained) / "model.safetensors"), self.shape)
            left = self.network.load_state_dict(weights, strict=False)
            unused = ("mask_token", "layers.0.residual_layer1")
            if left.unexpected_keys or [k for k in left.missing_keys
                                        if not any(part in k for part in unused)]:
                raise ValueError(f"{pretrained} does not hold the weights of {name}")
        # Two parts of the original network never take part in this answer.
        if not self.alternates:
            self.network.backbone.embeddings.mask_token.requires_grad_(False)
        self.network.neck.fusion_stage.layers[0].residual_layer1.requires_grad_(False)

        detail, middle = self.network.head.conv2.out_channels, self.shape["fusion"] // 2
        self.extras = nn.ModuleDict()
        if bins:
            self.register_buffer("steps", height_steps(bins), persistent=False)
            self.extras["bins"] = nn.Conv2d(detail, bins, 1)
            self.network.head.conv3.requires_grad_(False)
        if kinds:
            self.extras["kinds"] = nn.Conv2d(detail, 3, 1)
        if spread:
            self.extras["spread"] = nn.Conv2d(detail, 1, 1)
        if lean:
            self.extras["lean"] = nn.Linear(self.shape["hidden"] * (1 + self.alternates), 2)
            nn.init.zeros_(self.extras["lean"].weight)
            nn.init.zeros_(self.extras["lean"].bias)
        if sees_sharpness:
            self.sharpness = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 2 * middle))
            nn.init.zeros_(self.sharpness[-1].weight)
            nn.init.zeros_(self.sharpness[-1].bias)

    def _empty(self) -> nn.Module:
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

        shape = self.shape
        inside, taken = inside_shape(shape), shape["taken"]
        if self.alternates:  # a placeholder that is replaced below
            inside, taken = (8, 1, 4), (1, 2, 3, 4)
        network = DepthAnythingForDepthEstimation(DepthAnythingConfig(
            backbone_config={
                "model_type": "dinov2", "hidden_size": inside[0],
                "num_attention_heads": inside[1], "num_hidden_layers": inside[2],
                "image_size": 518, "patch_size": 14, "out_indices": list(taken),
                "apply_layernorm": True, "reshape_hidden_states": False},
            reassemble_hidden_size=shape["hidden"] * (1 + self.alternates),
            neck_hidden_sizes=list(shape["neck"]), fusion_hidden_size=shape["fusion"],
            head_hidden_size=32))
        if self.alternates:
            network.backbone = da3.AlternatingEncoder(
                *inside_shape(shape), shape["taken"], shape["alternates_from"])
            for layer in network.neck.reassemble_stage.layers:
                layer.projection.register_forward_hook(_add_place)
        return network

    def pretrained_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.network.backbone.parameters() if p.requires_grad]

    def everything(self, image: torch.Tensor, sharpness: torch.Tensor | None = None) -> dict:
        """The height and what the extras tell. `bins` and `kinds` are raw scores."""
        rows, columns = (side // self.multiple for side in image.shape[-2:])
        net, head = self.network, self.network.head
        patches = net.backbone(_standardise(image))
        patches = patches if self.alternates else patches.feature_maps
        x = head.conv1(net.neck(patches, rows, columns)[head.head_in_index])
        if self.sees_sharpness and sharpness is not None:
            octaves = torch.log2(sharpness.reshape(-1, 1).to(x) / SHARPEST)
            grow, shift = self.sharpness(octaves)[:, :, None, None].chunk(2, 1)
            x = x * (1 + grow) + shift
        x = F.interpolate(x, size=image.shape[-2:], mode="bilinear", align_corners=True)
        if self.alternates:
            x = da3.add_place(x)
        x = F.relu(head.conv2(x))
        found = {name: layer(patches[-1].mean(1) if name == "lean" else x).float()
                 for name, layer in self.extras.items()}
        if "spread" in found:
            found["spread"] = F.softplus(found["spread"]) + 0.05
        if "bins" in found:
            likely = found["bins"].softmax(1)
            found["height"] = (likely * self.steps[None, :, None, None]).sum(1, keepdim=True)
        else:
            found["height"] = self.scale * F.softplus(head.conv3(x).float())
        return found

    def forward(self, image: torch.Tensor, sharpness: torch.Tensor | None = None) -> torch.Tensor:
        return self.everything(image, sharpness)["height"]


def inside_shape(shape: dict) -> tuple[int, int, int]:
    return shape["hidden"], shape["heads"], shape["layers"]


def _add_place(module, inputs, output):
    return da3.add_place(output)


def build(name: str, pretrained: Path | None = None, **options) -> nn.Module:
    """`pretrained` is a folder with the encoder's starting weights. Trained files need none."""
    if name == "unet":
        return PlainUNet(**options)
    if name == "resnet34":
        return ResNetUNet(pretrained, **options)
    if name in SHAPES:
        return DepthAnythingHeight(pretrained, name, **options)
    raise ValueError(f"unknown network {name!r}. Choose from: {', '.join(NETWORKS)}")


def parameter_groups(network: nn.Module, lr: float, pretrained_lr: float) -> list[dict]:
    """Parts that already know something change slowly, so that they do not forget it."""
    slow = {id(p) for p in network.pretrained_parameters()}
    learn = [p for p in network.parameters() if p.requires_grad]
    groups = [{"params": [p for p in learn if id(p) not in slow], "lr": lr},
              {"params": [p for p in learn if id(p) in slow], "lr": pretrained_lr}]
    return [group for group in groups if group["params"]]


@torch.inference_mode()
def examine(network: nn.Module, image: torch.Tensor, flips: bool = False,
            sharpness: float = SHARPEST) -> dict[str, torch.Tensor]:
    """
    What the network says about one [3, H, W] photo that fits in memory, on the CPU: `height`
    [H, W] and, if it can tell, `spread` [H, W] and `lean` [2].
    """
    network.eval()
    height, width = image.shape[-2:]
    pad = (0, -width % network.multiple, 0, -height % network.multiple)
    image = F.pad(image[None], pad, mode="replicate").to(next(network.parameters()).device)

    def ask(photo):
        if not hasattr(network, "everything"):
            return {"height": network(photo)}
        told = {"sharpness": photo.new_tensor([sharpness])} if network.sees_sharpness else {}
        found = network.everything(photo, **told)
        return {name: found[name] for name in ("height", "spread", "lean") if name in found}

    found = ask(image)
    if flips:
        for name, value in ask(image.flip(-1)).items():
            back = value * value.new_tensor([1, -1]) if name == "lean" else value.flip(-1)
            found[name] = (found[name] + back) / 2
    return {name: (value[0] if name == "lean" else value[0, 0, :height, :width]).float().cpu()
            for name, value in found.items()}


def predict(network: nn.Module, image: torch.Tensor, flips: bool = False) -> torch.Tensor:
    """Only the heights of `examine`."""
    return examine(network, image, flips)["height"]
