from pathlib import Path

import h5py
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data/gamus_small")
SAMPLE_ID = "DC_01_25"

RGB_PATH = DATA_DIR / "images/train" / f"{SAMPLE_ID}_RGB.h5"
AGL_PATH = DATA_DIR / "heights/train" / f"{SAMPLE_ID}_AGL.h5"
CLS_PATH = DATA_DIR / "classes/train" / f"{SAMPLE_ID}_CLS.h5"

OUTPUT_PATH = DATA_DIR / f"{SAMPLE_ID}_visualization.png"


# ============================================================
# Load HDF5 dataset
# ============================================================

def load_h5(path):
    with h5py.File(path, "r") as f:
        data = f["image"][:]

    return data


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 70)
    print(f"Visualizing GAMUS sample: {SAMPLE_ID}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    rgb = load_h5(RGB_PATH)
    agl = load_h5(AGL_PATH)
    cls = load_h5(CLS_PATH)

    print("\nLoaded shapes:")
    print(f"RGB : {rgb.shape}")
    print(f"AGL : {agl.shape}")
    print(f"CLS : {cls.shape}")

    # --------------------------------------------------------
    # Verify spatial alignment
    # --------------------------------------------------------

    assert rgb.shape[:2] == agl.shape, \
        "RGB and AGL spatial dimensions do not match."

    assert rgb.shape[:2] == cls.shape, \
        "RGB and CLS spatial dimensions do not match."

    print("\nSpatial alignment:")
    print("RGB ↔ AGL : OK")
    print("RGB ↔ CLS : OK")

    # --------------------------------------------------------
    # Check AGL values
    # --------------------------------------------------------

    finite_mask = np.isfinite(agl)

    print("\nAGL statistics:")

    print(f"Minimum : {np.min(agl[finite_mask]):.4f} m")
    print(f"Maximum : {np.max(agl[finite_mask]):.4f} m")
    print(f"Mean    : {np.mean(agl[finite_mask]):.4f} m")
    print(f"Median  : {np.median(agl[finite_mask]):.4f} m")

    print(
        f"NaN count    : {np.isnan(agl).sum()}"
    )

    print(
        f"Inf count    : {np.isinf(agl).sum()}"
    )

    print(
        f"Zero-height pixels : {(agl == 0).sum()}"
    )

    # --------------------------------------------------------
    # Check class labels
    # --------------------------------------------------------

    unique_classes = np.unique(cls)

    print("\nCLS values:")
    print(unique_classes)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # RGB
    axes[0].imshow(rgb)
    axes[0].set_title("GAMUS RGB")
    axes[0].axis("off")

    # AGL
    agl_plot = axes[1].imshow(agl)
    axes[1].set_title("AGL / Height Above Ground")
    axes[1].axis("off")

    fig.colorbar(
        agl_plot,
        ax=axes[1],
        fraction=0.046,
        pad=0.04,
        label="Height (m)"
    )

    # Classes
    cls_plot = axes[2].imshow(cls)
    axes[2].set_title("Semantic Classes")
    axes[2].axis("off")

    fig.colorbar(
        cls_plot,
        ax=axes[2],
        fraction=0.046,
        pad=0.04,
        label="Class ID"
    )

    plt.suptitle(
        f"GAMUS Sample: {SAMPLE_ID}",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    print("\nVisualization saved to:")
    print(OUTPUT_PATH.resolve())

    plt.show()


if __name__ == "__main__":
    main()