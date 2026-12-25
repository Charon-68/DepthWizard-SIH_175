from pathlib import Path

import h5py
import numpy as np


DATA_DIR = Path("data/gamus_small")

SAMPLE_IDS = [
    "DC_01_25",
    "DC_02_24",
    "DC_02_25",
    "DC_02_27",
    "DC_03_23",
]


def load_h5(path):
    with h5py.File(path, "r") as f:
        return f["image"][:]


def inspect_sample(sample_id):

    agl_path = (
        DATA_DIR / "heights/train" / f"{sample_id}_AGL.h5"
    )

    cls_path = (
        DATA_DIR / "classes/train" / f"{sample_id}_CLS.h5"
    )

    agl = load_h5(agl_path)
    cls = load_h5(cls_path)

    print("\n" + "=" * 70)
    print(f"{sample_id}")
    print("=" * 70)

    # --------------------------------------------------------
    # All negative values
    # --------------------------------------------------------

    negative_mask = agl < 0

    negative_count = negative_mask.sum()

    print("\nNegative AGL pixels:")
    print(f"Count      : {negative_count:,}")
    print(
        f"Percentage : "
        f"{100 * negative_count / agl.size:.6f}%"
    )

    if negative_count > 0:

        negative_values = agl[negative_mask]

        print(
            "Unique negative values:",
            np.unique(negative_values)
        )

        # ----------------------------------------------------
        # Classes corresponding to negative AGL
        # ----------------------------------------------------

        negative_classes = cls[negative_mask]

        classes, counts = np.unique(
            negative_classes,
            return_counts=True
        )

        print("\nClasses at negative-AGL pixels:")

        for c, count in zip(classes, counts, strict=True):
            print(
                f"  class {int(c)}: "
                f"{count:,} pixels"
            )

    # --------------------------------------------------------
    # Zero AGL
    # --------------------------------------------------------

    zero_mask = agl == 0

    print("\nZero AGL pixels:")
    print(f"Count      : {zero_mask.sum():,}")
    print(
        f"Percentage : "
        f"{100 * zero_mask.sum() / agl.size:.4f}%"
    )

    zero_classes = cls[zero_mask]

    classes, counts = np.unique(
        zero_classes,
        return_counts=True
    )

    print("\nClasses at zero-AGL pixels:")

    for c, count in zip(classes, counts, strict=True):
        print(
            f"  class {int(c)}: "
            f"{count:,} pixels"
        )


def main():

    for sample_id in SAMPLE_IDS:
        inspect_sample(sample_id)


if __name__ == "__main__":
    main()