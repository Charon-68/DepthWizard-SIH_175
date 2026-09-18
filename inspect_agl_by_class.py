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


def main():

    print("=" * 80)
    print("GAMUS AGL DISTRIBUTION BY SEMANTIC CLASS")
    print("=" * 80)

    for sample_id in SAMPLE_IDS:

        agl_path = (
            DATA_DIR / "heights/train" / f"{sample_id}_AGL.h5"
        )

        cls_path = (
            DATA_DIR / "classes/train" / f"{sample_id}_CLS.h5"
        )

        agl = load_h5(agl_path)
        cls = load_h5(cls_path)

        print("\n" + "=" * 80)
        print(f"SAMPLE: {sample_id}")
        print("=" * 80)

        classes = np.unique(cls).astype(int)

        for class_id in classes:

            mask = cls == class_id
            values = agl[mask]

            negative = values < 0
            zero = values == 0
            positive = values > 0

            print(f"\nClass {class_id}")
            print("-" * 50)

            print(f"Pixels       : {len(values):,}")
            print(f"Min AGL      : {values.min():.4f} m")
            print(f"Max AGL      : {values.max():.4f} m")
            print(f"Mean AGL     : {values.mean():.4f} m")
            print(f"Median AGL   : {np.median(values):.4f} m")

            print(
                f"Negative     : "
                f"{negative.sum():,} "
                f"({100 * negative.mean():.3f}%)"
            )

            print(
                f"Zero         : "
                f"{zero.sum():,} "
                f"({100 * zero.mean():.3f}%)"
            )

            print(
                f"Positive     : "
                f"{positive.sum():,} "
                f"({100 * positive.mean():.3f}%)"
            )


if __name__ == "__main__":
    main()