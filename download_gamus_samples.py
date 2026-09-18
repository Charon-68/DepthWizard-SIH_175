from pathlib import Path
from huggingface_hub import hf_hub_download


# ============================================================
# Configuration
# ============================================================

REPO_ID = "earthflow/GAMUS"
REPO_TYPE = "dataset"
SPLIT = "train"

# Number of complete samples to download
NUM_SAMPLES = 5

# Local directory
OUTPUT_DIR = Path("data/gamus_small")


# ============================================================
# The sample IDs we discovered from the repository inspection
# ============================================================

SAMPLE_IDS = [
    "DC_01_25",
    "DC_02_24",
    "DC_02_25",
    "DC_02_27",
    "DC_03_23",
]


# ============================================================
# Helper function
# ============================================================

def download_file(remote_path: str, output_dir: Path):
    """
    Download one file from Hugging Face.

    local_dir preserves the repository-relative path, so files
    will be organized under:
    
        data/gamus_small/images/train/
        data/gamus_small/heights/train/
        data/gamus_small/classes/train/
    """

    print(f"\nDownloading:")
    print(f"  {remote_path}")

    local_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=remote_path,
        repo_type=REPO_TYPE,
        local_dir=output_dir,
    )

    print(f"  Saved to: {local_path}")

    return Path(local_path)


# ============================================================
# Main
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GAMUS SMALL SUBSET DOWNLOADER")
    print("=" * 70)

    selected_ids = SAMPLE_IDS[:NUM_SAMPLES]

    print(f"\nRepository : {REPO_ID}")
    print(f"Split      : {SPLIT}")
    print(f"Samples    : {len(selected_ids)}")
    print(f"Output     : {OUTPUT_DIR.resolve()}")

    total_files = 0

    for sample_id in selected_ids:

        print("\n" + "-" * 70)
        print(f"Processing sample: {sample_id}")
        print("-" * 70)

        files = [
            f"images/{SPLIT}/{sample_id}_RGB.h5",
            f"heights/{SPLIT}/{sample_id}_AGL.h5",
            f"classes/{SPLIT}/{sample_id}_CLS.h5",
        ]

        for remote_path in files:

            download_file(
                remote_path=remote_path,
                output_dir=OUTPUT_DIR,
            )

            total_files += 1

    print("\n" + "=" * 70)
    print("DOWNLOAD COMPLETE")
    print("=" * 70)

    print(f"Samples downloaded : {len(selected_ids)}")
    print(f"Files downloaded   : {total_files}")
    print(f"Local directory    : {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()