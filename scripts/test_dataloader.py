from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.gamus_dataset import GamusHeightDataset


# ============================================================
# Configuration
# ============================================================

DATA_ROOT = Path("data/gamus_small")

SAMPLE_IDS = [
    "DC_01_25",
    "DC_02_24",
    "DC_02_25",
    "DC_02_27",
    "DC_03_23",
]

CROP_SIZE = 512
BATCH_SIZE = 2


def main():

    print("=" * 70)
    print("GAMUS PyTorch Dataset / DataLoader Test")
    print("=" * 70)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = GamusHeightDataset(
        data_root=DATA_ROOT,
        sample_ids=SAMPLE_IDS,
        crop_size=CROP_SIZE,
        random_crop=False,
        horizontal_flip=False,
        vertical_flip=False,
    )

    print("\nDataset:")
    print(f"Number of samples: {len(dataset)}")
    print(f"Crop size:        {CROP_SIZE}")

    # --------------------------------------------------------
    # Test a single item
    # --------------------------------------------------------

    sample = dataset[0]

    print("\nSingle sample:")
    print(f"Sample ID : {sample['sample_id']}")

    print(f"Image     : {sample['image'].shape}")
    print(f"Height    : {sample['height'].shape}")
    print(f"Mask      : {sample['mask'].shape}")
    print(f"Class     : {sample['class'].shape}")

    print("\nSingle-sample dtypes:")
    print(f"Image     : {sample['image'].dtype}")
    print(f"Height    : {sample['height'].dtype}")
    print(f"Mask      : {sample['mask'].dtype}")
    print(f"Class     : {sample['class'].dtype}")

    print("\nSingle-sample ranges:")
    print(
        f"Image: "
        f"{sample['image'].min():.4f} → "
        f"{sample['image'].max():.4f}"
    )

    print(
        f"Height: "
        f"{sample['height'].min():.4f} → "
        f"{sample['height'].max():.4f} m"
    )

    print(
        f"Valid pixels: "
        f"{sample['mask'].sum().item():,} / "
        f"{sample['mask'].numel():,}"
    )

    # --------------------------------------------------------
    # DataLoader
    #
    # Start with num_workers=0 on Mac.
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    print("\nDataLoader:")
    print(f"Batch size:  {BATCH_SIZE}")
    print(f"Num workers: 0")

    # --------------------------------------------------------
    # Get first batch
    # --------------------------------------------------------

    batch = next(iter(loader))

    print("\nFirst batch:")

    print(
        f"Image : {batch['image'].shape}"
    )

    print(
        f"Height: {batch['height'].shape}"
    )

    print(
        f"Mask  : {batch['mask'].shape}"
    )

    print(
        f"Class : {batch['class'].shape}"
    )

    print(
        f"IDs   : {batch['sample_id']}"
    )

    # --------------------------------------------------------
    # Check expected shapes
    # --------------------------------------------------------

    expected_image_shape = (
        BATCH_SIZE,
        3,
        CROP_SIZE,
        CROP_SIZE,
    )

    expected_height_shape = (
        BATCH_SIZE,
        1,
        CROP_SIZE,
        CROP_SIZE,
    )

    assert batch["image"].shape == expected_image_shape
    assert batch["height"].shape == expected_height_shape
    assert batch["mask"].shape == expected_height_shape
    assert batch["class"].shape == expected_height_shape

    # --------------------------------------------------------
    # Verify finite values
    # --------------------------------------------------------

    assert torch.isfinite(
        batch["image"]
    ).all()

    assert torch.isfinite(
        batch["height"]
    ).all()

    # --------------------------------------------------------
    # Device test
    # --------------------------------------------------------

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("\nTesting device:")
    print(f"Device: {device}")

    image = batch["image"].to(device)
    height = batch["height"].to(device)
    mask = batch["mask"].to(device)

    print(f"Image device : {image.device}")
    print(f"Height device: {height.device}")
    print(f"Mask device  : {mask.device}")

    # Simple tensor operation
    mean_image = image.mean()
    valid_height_mean = height[mask].mean()

    print(
        f"\nMean normalized RGB: "
        f"{mean_image.item():.6f}"
    )

    print(
        f"Mean valid AGL: "
        f"{valid_height_mean.item():.6f} m"
    )

    print("\n" + "=" * 70)
    print("DATA PIPELINE TEST PASSED")
    print("=" * 70)


if __name__ == "__main__":
    main()