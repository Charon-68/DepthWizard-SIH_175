from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class GamusHeightDataset(Dataset):
    """
    PyTorch Dataset for the GAMUS RGB + AGL + CLS data.

    Each sample consists of:
        RGB  : H x W x 3 uint8
        AGL  : H x W float32
        CLS  : H x W float32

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
    ):
        self.data_root = Path(data_root)

        self.image_dir = self.data_root / "images" / "train"
        self.height_dir = self.data_root / "heights" / "train"
        self.class_dir = self.data_root / "classes" / "train"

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

        discovered_ids = sorted(
            path.name.replace("_RGB.h5", "")
            for path in self.image_dir.glob("*_RGB.h5")
        )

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
        """Verify RGB, AGL and CLS exist for every sample."""

        for sample_id in self.sample_ids:

            rgb_path = (
                self.image_dir /
                f"{sample_id}_RGB.h5"
            )

            agl_path = (
                self.height_dir /
                f"{sample_id}_AGL.h5"
            )

            cls_path = (
                self.class_dir /
                f"{sample_id}_CLS.h5"
            )

            if not rgb_path.exists():
                raise FileNotFoundError(
                    f"RGB file missing: {rgb_path}"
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
    def _load_h5(path: Path) -> np.ndarray:
        """Read the 'image' dataset from an H5 file."""

        with h5py.File(path, "r") as f:

            if "image" not in f:
                raise KeyError(
                    f"'image' dataset not found in {path}"
                )

            data = f["image"][:]

        return data

    @staticmethod
    def _random_crop(
        image: np.ndarray,
        height: np.ndarray,
        cls: np.ndarray,
        crop_size: int,
    ):
        """Apply the exact same random crop to all modalities."""

        h, w = height.shape

        if h < crop_size or w < crop_size:
            raise ValueError(
                f"Crop size {crop_size} is larger than "
                f"sample dimensions {h}x{w}"
            )

        if h == crop_size:
            top = 0
        else:
            top = np.random.randint(0, h - crop_size + 1)

        if w == crop_size:
            left = 0
        else:
            left = np.random.randint(0, w - crop_size + 1)

        image = image[
            top:top + crop_size,
            left:left + crop_size,
        ]

        height = height[
            top:top + crop_size,
            left:left + crop_size,
        ]

        cls = cls[
            top:top + crop_size,
            left:left + crop_size,
        ]

        return image, height, cls

    @staticmethod
    def _center_crop(
        image: np.ndarray,
        height: np.ndarray,
        cls: np.ndarray,
        crop_size: int,
    ):
        """Apply the same center crop to all modalities."""

        h, w = height.shape

        if h < crop_size or w < crop_size:
            raise ValueError(
                f"Crop size {crop_size} is larger than "
                f"sample dimensions {h}x{w}"
            )

        top = (h - crop_size) // 2
        left = (w - crop_size) // 2

        image = image[
            top:top + crop_size,
            left:left + crop_size,
        ]

        height = height[
            top:top + crop_size,
            left:left + crop_size,
        ]

        cls = cls[
            top:top + crop_size,
            left:left + crop_size,
        ]

        return image, height, cls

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
            if np.random.rand() < 0.5:
                image = np.flip(image, axis=1)
                height = np.flip(height, axis=1)
                cls = np.flip(cls, axis=1)

        if self.vertical_flip:
            if np.random.rand() < 0.5:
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

        rgb_path = (
            self.image_dir /
            f"{sample_id}_RGB.h5"
        )

        agl_path = (
            self.height_dir /
            f"{sample_id}_AGL.h5"
        )

        cls_path = (
            self.class_dir /
            f"{sample_id}_CLS.h5"
        )

        # ----------------------------------------------------
        # Load arrays
        # ----------------------------------------------------

        image = self._load_h5(rgb_path)
        height = self._load_h5(agl_path)
        cls = self._load_h5(cls_path)

        # ----------------------------------------------------
        # Validate shapes
        # ----------------------------------------------------

        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(
                f"{sample_id}: RGB shape is {image.shape}, "
                f"expected H x W x 3"
            )

        if height.ndim != 2:
            raise ValueError(
                f"{sample_id}: AGL shape is {height.shape}, "
                f"expected H x W"
            )

        if cls.ndim != 2:
            raise ValueError(
                f"{sample_id}: CLS shape is {cls.shape}, "
                f"expected H x W"
            )

        if image.shape[:2] != height.shape:
            raise ValueError(
                f"{sample_id}: RGB and AGL shapes do not match"
            )

        if image.shape[:2] != cls.shape:
            raise ValueError(
                f"{sample_id}: RGB and CLS shapes do not match"
            )

        # ----------------------------------------------------
        # Crop
        # ----------------------------------------------------

        if self.crop_size is not None:

            if self.random_crop:
                image, height, cls = self._random_crop(
                    image,
                    height,
                    cls,
                    self.crop_size,
                )
            else:
                image, height, cls = self._center_crop(
                    image,
                    height,
                    cls,
                    self.crop_size,
                )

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
        # AGL < 0 is excluded from height loss.
        # ----------------------------------------------------

        valid_mask = (
            np.isfinite(height)
            & (height >= 0.0)
        )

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
        }