from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.gamus_dataset import GamusHeightDataset


DATA_ROOT = Path("data/gamus_small")

SAMPLE_IDS = [
    "DC_01_25",
    "DC_02_24",
    "DC_02_25",
    "DC_02_27",
    "DC_03_23",
]

CROP_SIZE = 512


def main():

    dataset = GamusHeightDataset(
        data_root=DATA_ROOT,
        sample_ids=SAMPLE_IDS,
        crop_size=CROP_SIZE,
        random_crop=False,
        horizontal_flip=False,
        vertical_flip=False,
    )

    # --------------------------------------------------------
    # Select DC_02_24 because it contains negative AGL values
    # --------------------------------------------------------

    index = SAMPLE_IDS.index("DC_02_24")

    sample = dataset[index]

    image = sample["image"]
    height = sample["height"]
    mask = sample["mask"]
    cls = sample["class"]

    # --------------------------------------------------------
    # Convert tensors back to NumPy for visualization
    # --------------------------------------------------------

    image_np = image.permute(1, 2, 0).numpy()

    height_np = height.squeeze(0).numpy()
    mask_np = mask.squeeze(0).numpy()
    cls_np = cls.squeeze(0).numpy()

    # --------------------------------------------------------
    # Hide invalid AGL pixels in visualization
    # --------------------------------------------------------

    height_valid = np.where(
        mask_np,
        height_np,
        np.nan
    )

    # --------------------------------------------------------
    # Print statistics
    # --------------------------------------------------------

    print("=" * 70)
    print("PyTorch Dataset Visualization")
    print("=" * 70)

    print(f"\nSample ID: {sample['sample_id']}")

    print("\nShapes:")
    print(f"RGB    : {image.shape}")
    print(f"AGL    : {height.shape}")
    print(f"Mask   : {mask.shape}")
    print(f"Class  : {cls.shape}")

    print("\nMask:")
    print(f"Valid pixels  : {mask_np.sum():,}")
    print(f"Invalid pixels: {(~mask_np).sum():,}")

    print("\nAGL:")
    print(f"Raw min       : {height_np.min():.4f} m")
    print(f"Raw max       : {height_np.max():.4f} m")

    if mask_np.any():
        print(
            f"Valid min     : "
            f"{height_np[mask_np].min():.4f} m"
        )

        print(
            f"Valid max     : "
            f"{height_np[mask_np].max():.4f} m"
        )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(20, 5)
    )

    axes[0].imshow(image_np)
    axes[0].set_title("RGB")
    axes[0].axis("off")

    agl_plot = axes[1].imshow(height_valid)
    axes[1].set_title("AGL")
    axes[1].axis("off")

    fig.colorbar(
        agl_plot,
        ax=axes[1],
        label="Height (m)"
    )

    axes[2].imshow(mask_np)
    axes[2].set_title("Valid AGL Mask")
    axes[2].axis("off")

    axes[3].imshow(cls_np)
    axes[3].set_title("Semantic Classes")
    axes[3].axis("off")

    plt.suptitle(
        f"GAMUS Dataset Sample: {sample['sample_id']}"
    )

    plt.tight_layout()

    output_path = (
        DATA_ROOT /
        f"{sample['sample_id']}_dataloader_check.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(
        f"\nVisualization saved to:\n"
        f"{output_path.resolve()}"
    )

    plt.show()


if __name__ == "__main__":
    main()