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

    rgb_path = DATA_DIR / "images/train" / f"{sample_id}_RGB.h5"
    agl_path = DATA_DIR / "heights/train" / f"{sample_id}_AGL.h5"
    cls_path = DATA_DIR / "classes/train" / f"{sample_id}_CLS.h5"

    rgb = load_h5(rgb_path)
    agl = load_h5(agl_path)
    cls = load_h5(cls_path)

    # --------------------------------------------------------
    # Shape checks
    # --------------------------------------------------------

    assert rgb.shape[:2] == agl.shape
    assert rgb.shape[:2] == cls.shape

    # --------------------------------------------------------
    # AGL statistics
    # --------------------------------------------------------

    finite = np.isfinite(agl)
    agl_valid = agl[finite]

    zero_count = np.sum(agl == 0)
    total_pixels = agl.size
    zero_percentage = 100.0 * zero_count / total_pixels

    # --------------------------------------------------------
    # CLS statistics
    # --------------------------------------------------------

    unique_cls, counts_cls = np.unique(
        cls,
        return_counts=True
    )

    print("\n" + "=" * 70)
    print(f"SAMPLE: {sample_id}")
    print("=" * 70)

    print("\nShapes:")
    print(f"RGB : {rgb.shape}")
    print(f"AGL : {agl.shape}")
    print(f"CLS : {cls.shape}")

    print("\nRGB:")
    print(f"  dtype : {rgb.dtype}")
    print(f"  min   : {rgb.min()}")
    print(f"  max   : {rgb.max()}")
    print(f"  mean  : {rgb.mean():.4f}")

    print("\nAGL:")
    print(f"  dtype : {agl.dtype}")
    print(f"  min   : {agl_valid.min():.4f} m")
    print(f"  max   : {agl_valid.max():.4f} m")
    print(f"  mean  : {agl_valid.mean():.4f} m")
    print(f"  median: {np.median(agl_valid):.4f} m")

    print(f"  zero pixels: {zero_count:,}")
    print(f"  zero %     : {zero_percentage:.2f}%")
    print(f"  NaN count  : {np.isnan(agl).sum()}")
    print(f"  Inf count  : {np.isinf(agl).sum()}")

    print("\nCLS:")
    print(f"  dtype: {cls.dtype}")
    print("  class distribution:")

    for class_id, count in zip(unique_cls, counts_cls, strict=True):
        percentage = 100.0 * count / total_pixels
        print(
            f"    class {int(class_id):2d}: "
            f"{count:,} pixels "
            f"({percentage:.2f}%)"
        )


def main():

    print("=" * 70)
    print("GAMUS — COMPLETE SMALL-SUBSET INSPECTION")
    print("=" * 70)

    for sample_id in SAMPLE_IDS:
        inspect_sample(sample_id)


if __name__ == "__main__":
    main()