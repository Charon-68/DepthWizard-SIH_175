"""
Does our own version of Depth Anything 3 (src/da3.py) say the same as the original program?

    PYTHONPATH=ORIGINAL/src python -m cluster.check_da3 PHOTO MODEL_FOLDER [MODEL_FOLDER ...]

Both get the same weights and the same photo. Compared are the last numbers of the head, before
each program turns them into depth or height in its own way.

27 December 2026: Base differs by at most 6e-7 (504 wide), Mono-Large by 5e-4 (518 wide) with values
that spread by 0.07. At 504 wide Mono-Large differs by 6e-3, correlation 0.99998.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from src.networks import _standardise, build
from src.photo import read_photo


WIDTH = 518  # the size it was made for. For others, like 504, the two stretch a table differently


def last_of(module: torch.nn.Module, network, photo: torch.Tensor) -> torch.Tensor:
    """What the last convolution inside `module` says when `network` sees the photo."""
    said = []
    last = [m for m in module.modules() if isinstance(m, torch.nn.Conv2d)][-1]
    hook = last.register_forward_hook(lambda *a: said.append(a[2]))
    network(photo)
    hook.remove()
    return said[-1]


def main() -> None:
    from depth_anything_3.cfg import create_object
    from omegaconf import OmegaConf

    pixels = np.asarray(read_photo(Path(sys.argv[1])).rgb)[:518, :WIDTH]
    photo = torch.from_numpy(pixels.copy()).permute(2, 0, 1)[None].float()
    photo = photo / 255 if photo.max() > 1 else photo
    for folder in map(Path, sys.argv[2:]):
        config = json.loads((folder / "config.json").read_text())["config"]
        original = create_object(OmegaConf.create(config)).eval()
        weights = {k.removeprefix("model."): v
                   for k, v in load_file(folder / "model.safetensors").items()}
        original.load_state_dict(weights, strict=False)  # some fixed tables are not in the file
        ours = build(folder.name, folder).eval()
        with torch.inference_mode():
            head = original.head
            main_part = getattr(getattr(head, "scratch", head), "output_conv2", head)
            theirs = last_of(main_part, original, _standardise(photo)[:, None])
            mine = last_of(ours.network.head.conv3, ours, photo)
        theirs = -theirs.reshape(-1, *theirs.shape[-2:])[0]  # they say distance, we say nearness
        mine = mine[0, 0]
        same = np.corrcoef(theirs.flatten().numpy(), mine.flatten().numpy())[0, 1]
        print(f"{folder.name}: largest difference {(theirs - mine).abs().max():.1e}, "
              f"spread of the values {theirs.std():.2f}, correlation {same:.7f}", flush=True)


if __name__ == "__main__":
    main()
