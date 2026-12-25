from pathlib import Path

from datasets import load_dataset
from PIL import Image


REPO_ID = "earthflow/GAMUS"

OUTPUT_DIR = Path("data/gamus_small")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 5


def save_image(image, path):
    """
    Save a PIL image safely.
    """
    if isinstance(image, Image.Image):
        image.save(path)
        return True

    return False


def main():
    print("=" * 60)
    print("Streaming GAMUS and saving a small subset")
    print("=" * 60)

    dataset = load_dataset(
        REPO_ID,
        split="train",
        streaming=True,
    )

    print(f"\nSaving first {NUM_SAMPLES} samples...")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")

    for idx, sample in enumerate(dataset):

        if idx >= NUM_SAMPLES:
            break

        print(f"\nProcessing sample {idx}")

        print("Available fields:", list(sample.keys()))

        for key, value in sample.items():

            print(f"  {key}: {type(value)}")

            # If the field is an image, save it.
            if isinstance(value, Image.Image):

                filename = OUTPUT_DIR / f"sample_{idx}_{key}.png"

                save_image(value, filename)

                print(f"    Saved → {filename}")

    print("\nFinished.")


if __name__ == "__main__":
    main()