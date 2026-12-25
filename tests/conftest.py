import h5py
import numpy as np
import pytest


@pytest.fixture
def make_tile(tmp_path):
    """Write one small GAMUS-style tile. The three layers encode the same pixel positions."""

    def write(sample_id="DC_00_00", split="train", size=64, height=None, cls=None, rgb=None,
              photo_suffix="RGB"):
        rows, cols = np.mgrid[0:size, 0:size]
        layers = {
            "images": (photo_suffix, np.stack([rows, cols, rows * 0], -1).astype(np.uint8)
                       if rgb is None else rgb),
            "heights": ("AGL", (rows * size + cols).astype(np.float32)
                        if height is None else height),
            "classes": ("CLS", (rows % 7).astype(np.float32) if cls is None else cls),
        }
        for folder, (suffix, data) in layers.items():
            path = tmp_path / folder / split
            path.mkdir(parents=True, exist_ok=True)
            with h5py.File(path / f"{sample_id}_{suffix}.h5", "w") as f:
                f["image"] = data
        return tmp_path

    return write
