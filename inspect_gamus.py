from huggingface_hub import HfApi


REPO_ID = "earthflow/GAMUS"
SPLIT = "train"

api = HfApi()

print("=" * 60)
print("Inspecting GAMUS repository structure")
print("=" * 60)

for folder in ["images/train", "heights/train", "classes/train"]:
    print(f"\n{'=' * 60}")
    print(f"Folder: {folder}")
    print(f"{'=' * 60}")

    files = api.list_repo_tree(
        repo_id=REPO_ID,
        path_in_repo=folder,
        recursive=False,
        repo_type="dataset",
    )

    count = 0

    for item in files:
        print(f"{item.path}")

        count += 1

        # Only show the first 10 files
        if count >= 10:
            break

    print(f"\nDisplayed: {count} files")