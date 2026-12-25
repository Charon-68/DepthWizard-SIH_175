from pathlib import Path
import h5py
import numpy as np


DATA_DIR = Path("data/gamus_small")

SAMPLE_ID = "DC_01_25"


FILES = {
    "RGB": DATA_DIR / "images/train" / f"{SAMPLE_ID}_RGB.h5",
    "AGL": DATA_DIR / "heights/train" / f"{SAMPLE_ID}_AGL.h5",
    "CLS": DATA_DIR / "classes/train" / f"{SAMPLE_ID}_CLS.h5",
}


def inspect_h5(name, path):
    print("\n" + "=" * 70)
    print(f"{name}")
    print("=" * 70)

    print(f"File: {path}")
    print(f"Exists: {path.exists()}")

    if not path.exists():
        return

    with h5py.File(path, "r") as f:

        print("\nTop-level keys:")
        print(list(f.keys()))

        def visitor(key, obj):
            print(f"\nPath: {key}")
            print(f"Type: {type(obj).__name__}")

            if isinstance(obj, h5py.Dataset):
                print(f"Shape: {obj.shape}")
                print(f"Dtype: {obj.dtype}")

                # Read the complete dataset only if reasonably small.
                data = obj[...]

                print(f"Minimum: {np.min(data)}")
                print(f"Maximum: {np.max(data)}")
                print(f"Mean: {np.mean(data):.6f}")

                if name == "CLS":
                    unique = np.unique(data)
                    print(f"Number of unique values: {len(unique)}")
                    print(f"Unique values: {unique[:100]}")

        f.visititems(visitor)


def main():

    print("=" * 70)
    print("GAMUS HDF5 INSPECTION")
    print("=" * 70)

    for name, path in FILES.items():
        inspect_h5(name, path)


if __name__ == "__main__":
    main()