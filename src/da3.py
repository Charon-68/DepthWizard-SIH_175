"""
Depth Anything 3, as far as one photo needs it (github.com/ByteDance-Seed/Depth-Anything-3,
Apache-2.0). Written anew for this project after reading the original, with its weights in mind.

The Base model was made for several photos of one scene. Its later blocks take turns: one looks
within a photo, the next at all photos together. With a single photo both see the same patches,
but the second kind ignores where they lie.
"""

import re

import torch
import torch.nn.functional as F
from torch import nn


def turn(x: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """
    Rotary positions for [..., N, D] with `places` [N, 2]: half of the numbers turn with the row,
    half with the column. Two patches then compare by their distance, not by where they are.
    """
    quarter = x.shape[-1] // 4
    speeds = 100 ** -(torch.arange(quarter, device=x.device) / quarter)
    turned = []
    for part, place in zip(x.float().chunk(2, -1), places.unbind(-1), strict=True):
        angles = place[:, None] * speeds
        a, b = part.chunk(2, -1)
        turned += [a * angles.cos() - b * angles.sin(), b * angles.cos() + a * angles.sin()]
    return torch.cat(turned, -1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, size: int, heads: int, places: bool):
        super().__init__()
        self.heads = heads
        self.qkv, self.proj = nn.Linear(size, 3 * size), nn.Linear(size, size)
        self.q_norm, self.k_norm = (nn.LayerNorm(size // heads) if places else nn.Identity()
                                    for _ in range(2))

    def forward(self, x: torch.Tensor, places: torch.Tensor | None) -> torch.Tensor:
        batch, count, size = x.shape
        q, k, v = self.qkv(x).reshape(batch, count, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        if places is not None:
            q, k = turn(q, places), turn(k, places)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, count, size))


class Block(nn.Module):
    def __init__(self, size: int, heads: int, places: bool):
        super().__init__()
        self.norm1, self.norm2 = (nn.LayerNorm(size, eps=1e-6) for _ in range(2))
        self.attn = Attention(size, heads, places)
        self.fc1, self.fc2 = nn.Linear(size, 4 * size), nn.Linear(4 * size, size)
        self.scale1, self.scale2 = (nn.Parameter(torch.ones(size)) for _ in range(2))

    def forward(self, x: torch.Tensor, places: torch.Tensor | None) -> torch.Tensor:
        x = x + self.scale1 * self.attn(self.norm1(x), places)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class AlternatingEncoder(nn.Module):
    """Gives, for each block in `taken` (counted from 1), one row of numbers per patch."""

    patch = 14

    def __init__(self, hidden: int, heads: int, layers: int, taken: tuple, alternates_from: int,
                 side: int = 37):
        super().__init__()
        self.taken, self.start = tuple(taken), alternates_from
        self.patches = nn.Conv2d(3, hidden, self.patch, self.patch)
        self.first = nn.Parameter(torch.zeros(1, 1, hidden))
        self.camera = nn.Parameter(torch.zeros(1, 2, hidden))
        self.positions = nn.Parameter(torch.zeros(1, 1 + side ** 2, hidden))
        self.blocks = nn.ModuleList(Block(hidden, heads, i >= alternates_from)
                                    for i in range(layers))
        self.norm, self.out_norm = nn.LayerNorm(hidden), nn.LayerNorm(2 * hidden)

    def _positions(self, rows: int, columns: int) -> torch.Tensor:
        side = round((self.positions.shape[1] - 1) ** 0.5)
        if (rows, columns) == (side, side):
            return self.positions
        grid = self.positions[:, 1:].reshape(1, side, side, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=((rows + 0.1) / side, (columns + 0.1) / side),
                             mode="bicubic")  # the 0.1 is how the encoder was trained
        return torch.cat([self.positions[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    def forward(self, image: torch.Tensor) -> list[torch.Tensor]:
        x = self.patches(image)
        rows, columns = x.shape[-2:]
        x = torch.cat([self.first.expand(len(x), -1, -1), x.flatten(2).transpose(1, 2)], 1)
        x = x + self._positions(rows, columns).to(x.dtype)
        grid = torch.cartesian_prod(torch.arange(rows, device=x.device),
                                    torch.arange(columns, device=x.device)) + 1
        real = torch.cat([grid.new_zeros(1, 2), grid]).float()
        same = real.clamp(max=1)  # every patch in one place
        found, within = [], x
        for i, block in enumerate(self.blocks):
            if i == self.start:
                x = torch.cat([self.camera[:, :1].expand(len(x), -1, -1).to(x.dtype), x[:, 1:]], 1)
            across_photos = i >= self.start and i % 2 == 1
            x = block(x, None if i < self.start else same if across_photos else real)
            within = within if across_photos else x
            if i + 1 in self.taken:
                found.append(self.out_norm(torch.cat([within, self.norm(x)], -1)))
        return found


def add_place(x: torch.Tensor) -> torch.Tensor:
    """Add a faint pattern of waves that tells each pixel of [B, C, H, W] where it lies."""
    (channels, height, width), diagonal = x.shape[1:], (x.shape[-1] ** 2 + x.shape[-2] ** 2) ** 0.5
    speeds = 100 ** -(torch.arange(channels // 4, device=x.device) / (channels // 4))
    waves = []
    for length, view in ((width, (1, 1, -1)), (height, (1, -1, 1))):
        reach = (length - 1) / diagonal
        place = torch.linspace(-reach, reach, length, device=x.device).reshape(view)
        angles = (place * speeds[:, None, None]).expand(-1, height, width)
        waves += [angles.sin(), angles.cos()]
    return x + 0.1 * torch.cat(waves).to(x.dtype)


HEAD = [  # published name -> name in the Depth Anything of `transformers`
    (r"head\.projects\.(\d)\.", r"neck.reassemble_stage.layers.\1.projection."),
    (r"head\.resize_layers\.(\d)\.", r"neck.reassemble_stage.layers.\1.resize."),
    (r"head\.scratch\.output_conv1\.", "head.conv1."),
    (r"head\.scratch\.output_conv2\.0\.", "head.conv2."),
    (r"head\.scratch\.output_conv2\.2\.", "head.conv3."),
]
BLOCK = [("mlp.fc", "fc"), ("ls1.gamma", "scale1"), ("ls2.gamma", "scale2")]
PLAIN_BLOCK = [("attn.proj.", "attention.o_proj."), ("ls1.gamma", "layer_scale1.lambda1"),
               ("ls2.gamma", "layer_scale2.lambda1")]
ENCODER = {"cls_token": "first", "camera_token": "camera", "pos_embed": "positions"}
PLAIN_ENCODER = {"cls_token": "embeddings.cls_token", "pos_embed": "embeddings.position_embeddings"}


def rename(published: dict[str, torch.Tensor], shape: dict) -> dict[str, torch.Tensor]:
    """Give published weights the names used here, and drop what serves other tasks."""
    alternates, renamed = "alternates_from" in shape, {}
    for name, value in published.items():
        name = name.removeprefix("model.")
        if name.startswith("backbone.pretrained."):
            name = name.removeprefix("backbone.pretrained.")
            if block := re.match(r"blocks\.(\d+)\.(.*)", name):
                number, part = block.groups()
                if not alternates and part.startswith("attn.qkv."):
                    kind = part.rsplit(".", 1)[-1]
                    for one, third in zip("qkv", value.chunk(3), strict=True):
                        renamed[f"backbone.encoder.layer.{number}.attention.{one}_proj."
                                f"{kind}"] = third
                    continue
                for old, new in BLOCK if alternates else PLAIN_BLOCK:
                    part = part.replace(old, new)
                name = f"blocks.{number}.{part}" if alternates else f"encoder.layer.{number}.{part}"
            elif alternates:
                name = ENCODER.get(name, name.replace("patch_embed.proj.", "patches."))
            else:
                name = PLAIN_ENCODER.get(name, name).replace(
                    "patch_embed.proj.", "embeddings.patch_embeddings.projection.")
                name = re.sub(r"^norm\.", "layernorm.", name)
            renamed[f"backbone.{name}"] = value
        elif name.startswith("head.norm."):
            renamed[name.replace("head.norm.", "backbone.out_norm.")] = value
        elif found := re.match(r"head\.scratch\.layer(\d)_rn\.(.*)", name):
            renamed[f"neck.convs.{int(found[1]) - 1}.{found[2]}"] = value
        elif found := re.match(r"head\.scratch\.refinenet(\d)\.(.*)", name):
            part = found[2].replace("out_conv.", "projection.").replace("conv", "convolution")
            part = part.replace("resConfUnit", "residual_layer")
            renamed[f"neck.fusion_stage.layers.{4 - int(found[1])}.{part}"] = value
        else:
            for old, new in HEAD:
                if re.match(old, name):
                    name = re.sub(old, new, name)
                    # Distance becomes nearness, and the second channel, how sure it is, goes.
                    renamed[name] = -value[:1] if name.startswith("head.conv3.") else value
    return renamed
