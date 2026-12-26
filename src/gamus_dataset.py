from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


# Photos of DC and Philadelphia end in _RGB.h5. Photos of New York end in _IMG.h5.
PHOTO_SUFFIXES = ("_RGB.h5", "_IMG.h5")

# Washington DC marks missing heights with -5. New York's real heights go down to about -3.
MISSING_BELOW = -4.0

# Metres on the ground. The GAMUS paper says 0.33 for all cities, but that cannot be: the tiles
# of Washington DC would cover 247 square km, and the whole city has 177. Tennis courts, which
# are 23.77 m long everywhere, measure about 94 pixels, so a pixel is 0.25 m.
GAMUS_PIXEL = 0.25

# Tiles whose published heights are wrong, found by scripts/check_tiles.py
BAD_TILES = Path(__file__).resolve().parents[1] / "splits" / "bad_tiles.txt"


def pixel_size(layer: h5py.Dataset) -> float:
    """Tiles that this project made from other sources carry their own pixel size."""
    return float(layer.attrs.get("metres_per_pixel", GAMUS_PIXEL))


def photo_lean(layer: h5py.Dataset) -> tuple[float, float]:
    """
    Which way tall things lean in a photo that was not taken from straight above: how many of
    its pixels the top lies further down and further right than the foot, for each metre of
    height. NaN if nobody measured it, which is not the same as zero.
    """
    down, across = layer.attrs.get("lean", (float("nan"),) * 2)
    return float(down), float(across)


def tile_id(photo_name: str) -> str:
    """'NYC_22835_IMG.h5' -> 'NYC_22835'"""
    return photo_name.rsplit("_", 1)[0]


class GamusHeightDataset(Dataset):
    """
    PyTorch Dataset for the GAMUS RGB + AGL + CLS data.

    Each sample consists of:
        RGB  : H x W x 3 uint8
        AGL  : H x W float32
        CLS  : H x W float32

    Only the cropped window is read from disk. Crops and flips use torch's random
    generator, so torch.manual_seed makes them repeatable.

    Returned tensors:
        image  : [3, H, W], float32, values in [0, 1]
        height : [1, H, W], float32, AGL in metres
        mask   : [1, H, W], bool
        class  : [1, H, W], long
    """

    def __init__(
        self,
        data_root: str | Path,
        sample_ids: Optional[list[str]] = None,
        crop_size: Optional[int] = 512,
        random_crop: bool = False,
        horizontal_flip: bool = False,
        vertical_flip: bool = False,
        split: str = "train",
        bad_tiles: Path = BAD_TILES,
    ):
        self.data_root = Path(data_root)
        self.split = split

        self.image_dir = self.data_root / "images" / split
        self.height_dir = self.data_root / "heights" / split
        self.class_dir = self.data_root / "classes" / split

        self.crop_size = crop_size
        self.random_crop = random_crop
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"RGB directory not found: {self.image_dir}"
            )

        # ----------------------------------------------------
        # Discover sample IDs automatically
        # ----------------------------------------------------

        bad = set()
        if bad_tiles.exists():
            lines = bad_tiles.read_text("utf-8").splitlines()
            bad = {line.split()[0] for line in lines if line.strip()}

        self.photos = {
            tile_id(path.name): path
            for suffix in PHOTO_SUFFIXES
            for path in self.image_dir.glob(f"*{suffix}")
            if tile_id(path.name) not in bad
        }
        discovered_ids = sorted(self.photos)

        if not discovered_ids:
            raise RuntimeError(
                f"No RGB H5 files found in {self.image_dir}"
            )

        # Use requested IDs if provided.
        if sample_ids is not None:
            missing = set(sample_ids) - set(discovered_ids)

            if missing:
                raise FileNotFoundError(
                    f"Requested sample IDs not found: {sorted(missing)}"
                )

            self.sample_ids = sorted(sample_ids)

        else:
            self.sample_ids = discovered_ids

        # ----------------------------------------------------
        # Verify that all 3 files exist
        # ----------------------------------------------------

        self._verify_files()

    def _verify_files(self) -> None:
        """Verify that every photo has its AGL and CLS files."""

        for sample_id in self.sample_ids:

            agl_path = (
                self.height_dir /
                f"{sample_id}_AGL.h5"
            )

            cls_path = (
                self.class_dir /
                f"{sample_id}_CLS.h5"
            )

            if not agl_path.exists():
                raise FileNotFoundError(
                    f"AGL file missing: {agl_path}"
                )

            if not cls_path.exists():
                raise FileNotFoundError(
                    f"CLS file missing: {cls_path}"
                )

    @staticmethod
    def _open_layer(file: h5py.File) -> h5py.Dataset:
        """Every GAMUS file keeps its array under the name 'image'."""

        if "image" not in file:
            raise KeyError(
                f"'image' dataset not found in {file.filename}"
            )

        if not isinstance(file.get("image", getlink=True), h5py.HardLink):
            raise ValueError(
                f"{file.filename} points at another file, "
                f"which a GAMUS tile never does"
            )

        layer = file["image"]

        if layer.external or layer.is_virtual:
            raise ValueError(
                f"{file.filename} takes its data from another file, "
                f"which a GAMUS tile never does"
            )

        return layer

    def _crop_window(self, sample_id: str, h: int, w: int) -> tuple[slice, slice]:
        """Choose one window, used for all three layers."""

        size = self.crop_size

        if size is None:
            return slice(0, h), slice(0, w)

        if h < size or w < size:
            raise ValueError(
                f"{sample_id}: crop size {size} is larger than "
                f"sample dimensions {h}x{w}"
            )

        if self.random_crop:
            top = int(torch.randint(h - size + 1, ()))
            left = int(torch.randint(w - size + 1, ()))
        else:
            top = (h - size) // 2
            left = (w - size) // 2

        return slice(top, top + size), slice(left, left + size)

    def _augment(
        self,
        image: np.ndarray,
        height: np.ndarray,
        cls: np.ndarray,
    ):
        """
        Apply identical spatial augmentations to RGB,
        AGL and semantic classes.
        """

        if self.horizontal_flip:
            if torch.rand(()) < 0.5:
                image = np.flip(image, axis=1)
                height = np.flip(height, axis=1)
                cls = np.flip(cls, axis=1)

        if self.vertical_flip:
            if torch.rand(()) < 0.5:
                image = np.flip(image, axis=0)
                height = np.flip(height, axis=0)
                cls = np.flip(cls, axis=0)

        return image, height, cls

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int):

        sample_id = self.sample_ids[index]

        # ----------------------------------------------------
        # File paths
        # ----------------------------------------------------

        rgb_path = self.photos[sample_id]

        agl_path = (
            self.height_dir /
            f"{sample_id}_AGL.h5"
        )

        cls_path = (
            self.class_dir /
            f"{sample_id}_CLS.h5"
        )

        # ----------------------------------------------------
        # Check shapes, then read the same window of each layer
        # ----------------------------------------------------

        with (
            h5py.File(rgb_path, "r") as rgb_file,
            h5py.File(agl_path, "r") as agl_file,
            h5py.File(cls_path, "r") as cls_file,
        ):
            rgb_layer = self._open_layer(rgb_file)
            agl_layer = self._open_layer(agl_file)
            cls_layer = self._open_layer(cls_file)

            if rgb_layer.ndim != 3 or rgb_layer.shape[-1] != 3:
                raise ValueError(
                    f"{sample_id}: RGB shape is {rgb_layer.shape}, "
                    f"expected H x W x 3"
                )

            for name, layer in (("AGL", agl_layer), ("CLS", cls_layer)):
                if layer.ndim != 2:
                    raise ValueError(
                        f"{sample_id}: {name} shape is {layer.shape}, "
                        f"expected H x W"
                    )
                if layer.shape != rgb_layer.shape[:2]:
                    raise ValueError(
                        f"{sample_id}: RGB and {name} shapes do not match"
                    )

            window = self._crop_window(sample_id, *agl_layer.shape)
            pixel = pixel_size(rgb_layer)
            image = rgb_layer[window]
            height = agl_layer[window]
            cls = cls_layer[window]

        # ----------------------------------------------------
        # Spatial augmentation
        # ----------------------------------------------------

        image, height, cls = self._augment(
            image,
            height,
            cls,
        )

        # np.flip can produce negative strides.
        # np.ascontiguousarray fixes that before torch conversion.
        image = np.ascontiguousarray(image)
        height = np.ascontiguousarray(height)
        cls = np.ascontiguousarray(cls)

        # ----------------------------------------------------
        # Build valid-height mask
        #
        # AGL == 0 is valid.
        # AGL == -5 means "not measured" and is excluded.
        # AGL just below 0 is real ground (New York), so it counts as 0.
        # ----------------------------------------------------

        valid_mask = (
            np.isfinite(height)
            & (height > MISSING_BELOW)
        )

        height = np.where(valid_mask, np.maximum(height, 0), height)

        # ----------------------------------------------------
        # Convert RGB
        # H x W x 3 uint8
        # →
        # 3 x H x W float32
        # [0, 255] → [0, 1]
        # ----------------------------------------------------

        image = image.astype(
            np.float32
        ) / 255.0

        image = np.transpose(
            image,
            (2, 0, 1),
        )

        # ----------------------------------------------------
        # Convert AGL
        # H x W
        # →
        # 1 x H x W
        # ----------------------------------------------------

        height = height.astype(
            np.float32
        )

        height = np.expand_dims(
            height,
            axis=0,
        )

        # ----------------------------------------------------
        # Convert mask
        # ----------------------------------------------------

        valid_mask = np.expand_dims(
            valid_mask,
            axis=0,
        )

        # ----------------------------------------------------
        # Convert classes
        # ----------------------------------------------------

        cls = cls.astype(
            np.int64
        )

        cls = np.expand_dims(
            cls,
            axis=0,
        )

        # ----------------------------------------------------
        # NumPy → PyTorch
        # ----------------------------------------------------

        image_tensor = torch.from_numpy(image)
        height_tensor = torch.from_numpy(height)
        mask_tensor = torch.from_numpy(valid_mask)
        class_tensor = torch.from_numpy(cls)

        return {
            "image": image_tensor,
            "height": height_tensor,
            "mask": mask_tensor,
            "class": class_tensor,
            "sample_id": sample_id,
            "metres_per_pixel": pixel,
        }