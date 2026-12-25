from pathlib import Path
import h5py
import numpy as np
import matplotlib.pyplot as plt


DATA_DIR = Path("data/gamus_small")

SAMPLE_ID = "DC_02_24"


def load_h5(path):
    with h5py.File(path, "r") as f:
        return f["image"][:]


def main():

    rgb = load_h5(
        DATA_DIR / "images/train" / f"{SAMPLE_ID}_RGB.h5"
    )

    agl = load_h5(
        DATA_DIR / "heights/train" / f"{SAMPLE_ID}_AGL.h5"
    )

    cls = load_h5(
        DATA_DIR / "classes/train" / f"{SAMPLE_ID}_CLS.h5"
    )

    negative_mask = agl < 0

    # Mask everything except negative values
    negative_only = np.where(
        negative_mask,
        agl,
        np.nan
    )

    fig, axes = plt.subplots(
        1, 4,
        figsize=(20, 5)
    )

    axes[0].imshow(rgb)
    axes[0].set_title("RGB")
    axes[0].axis("off")

    axes[1].imshow(agl)
    axes[1].set_title("AGL")
    axes[1].axis("off")

    im = axes[2].imshow(negative_only)
    axes[2].set_title("Negative AGL Only")
    axes[2].axis("off")

    fig.colorbar(
        im,
        ax=axes[2],
        label="AGL (m)"
    )

    axes[3].imshow(cls)
    axes[3].set_title("Semantic Classes")
    axes[3].axis("off")

    plt.suptitle(
        f"GAMUS: {SAMPLE_ID}"
    )

    plt.tight_layout()

    output = (
        DATA_DIR /
        f"{SAMPLE_ID}_negative_analysis.png"
    )

    plt.savefig(
        output,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"Saved: {output.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()