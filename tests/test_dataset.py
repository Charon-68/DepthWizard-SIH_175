import h5py
import numpy as np
import pytest
import torch

from src.gamus_dataset import GamusHeightDataset


def positions(sample):
    """Recover each pixel's (row, column) from the photo, as encoded by make_tile."""
    return (sample["image"][:2] * 255).round().long()


def assert_aligned(sample, size=64):
    rows, cols = positions(sample)
    assert torch.equal(sample["height"][0].long(), rows * size + cols)
    assert torch.equal(sample["class"][0], rows % 7)


def test_shapes_types_and_scale(make_tile):
    sample = GamusHeightDataset(make_tile(), crop_size=32)[0]
    assert sample["image"].shape == (3, 32, 32) and sample["image"].dtype == torch.float32
    assert sample["height"].shape == (1, 32, 32) and sample["height"].dtype == torch.float32
    assert sample["mask"].dtype == torch.bool and sample["class"].dtype == torch.int64
    assert 0 <= sample["image"].min() and sample["image"].max() <= 1


def test_centre_crop_takes_the_middle(make_tile):
    sample = GamusHeightDataset(make_tile(), crop_size=32)[0]
    rows, cols = positions(sample)
    assert (rows[0, 0], cols[0, 0], rows[-1, -1], cols[-1, -1]) == (16, 16, 47, 47)


def test_layers_stay_aligned_through_random_crops_and_flips(make_tile):
    dataset = GamusHeightDataset(
        make_tile(), crop_size=24, random_crop=True, horizontal_flip=True, vertical_flip=True
    )
    corners = set()
    for _ in range(40):
        sample = dataset[0]
        assert_aligned(sample)
        rows, cols = positions(sample)
        corners.add((int(rows[0, 0]), int(cols[0, 0])))
    assert len(corners) > 20


def test_torch_seed_makes_augmentation_repeatable(make_tile):
    dataset = GamusHeightDataset(
        make_tile(), crop_size=24, random_crop=True, horizontal_flip=True, vertical_flip=True
    )
    runs = []
    for _ in range(2):
        torch.manual_seed(7)
        runs.append(torch.stack([dataset[0]["height"] for _ in range(8)]))
    assert torch.equal(*runs)


def test_missing_heights_are_masked_but_zero_is_kept(make_tile):
    height = np.ones((64, 64), np.float32)
    height[0, 0], height[0, 1], height[0, 2], height[0, 3] = -5, np.nan, np.inf, 0
    sample = GamusHeightDataset(make_tile(height=height), crop_size=None)[0]
    assert sample["mask"][0, 0, :5].tolist() == [False, False, False, True, True]
    assert sample["mask"].sum() == 64 * 64 - 3


def test_ground_measured_slightly_below_zero_counts_as_ground(make_tile):
    # New York has no fill value. 11% of its pixels are ground or water between -2.9 and 0.
    height = np.ones((64, 64), np.float32)
    height[0, :3] = -0.4, -2.8, -5
    sample = GamusHeightDataset(make_tile(height=height), crop_size=None)[0]
    assert sample["mask"][0, 0, :3].tolist() == [True, True, False]
    assert sample["height"][0, 0, :2].tolist() == [0, 0]


def test_each_split_reads_its_own_folder(make_tile):
    make_tile("DC_00_00", split="train")
    root = make_tile("NYC_00_00", split="test")
    assert GamusHeightDataset(root, crop_size=32).sample_ids == ["DC_00_00"]
    assert GamusHeightDataset(root, crop_size=32, split="test").sample_ids == ["NYC_00_00"]
    with pytest.raises(FileNotFoundError, match="val"):
        GamusHeightDataset(root, split="val")


def test_new_york_photos_have_another_file_name(make_tile):
    # In GAMUS, NYC photos end in _IMG.h5. DC and PHL photos end in _RGB.h5.
    make_tile("DC_00_00")
    root = make_tile("NYC_22835", photo_suffix="IMG")
    dataset = GamusHeightDataset(root, crop_size=32)
    assert dataset.sample_ids == ["DC_00_00", "NYC_22835"]
    assert_aligned(dataset[1])


def test_problems_are_reported_with_the_tile_name(make_tile):
    root = make_tile()
    with pytest.raises(FileNotFoundError, match="DC_99_99"):
        GamusHeightDataset(root, sample_ids=["DC_99_99"])
    with pytest.raises(ValueError, match="larger than"):
        GamusHeightDataset(root, crop_size=65)[0]

    make_tile("DC_00_01", cls=np.zeros((32, 32), np.float32))
    with pytest.raises(ValueError, match="DC_00_01: RGB and CLS shapes do not match"):
        GamusHeightDataset(root, sample_ids=["DC_00_01"], crop_size=16)[0]

    (root / "heights/train/DC_00_00_AGL.h5").unlink()
    with pytest.raises(FileNotFoundError, match="AGL file missing"):
        GamusHeightDataset(root)


def test_a_tile_that_points_to_another_file_is_refused(make_tile, tmp_path):
    """HDF5 can store "my data is in that other file", which would leak a file into a picture."""
    root = make_tile("DC_09_09")
    (tmp_path / "private.txt").write_bytes(b"secret" * 4000)
    path = root / "images/train/DC_09_09_RGB.h5"
    path.unlink()
    with h5py.File(path, "w") as file:
        file.create_dataset("image", (64, 64, 3), "u1",
                            external=[(str(tmp_path / "private.txt"), 0, 64 * 64 * 3)])
    with pytest.raises(ValueError, match="another file"):
        GamusHeightDataset(root, crop_size=None)[0]


def test_a_tile_that_points_at_another_file_is_refused(make_tile, tmp_path):
    root = make_tile()
    height = root / "heights/train/DC_00_00_AGL.h5"
    height.rename(tmp_path / "elsewhere.h5")
    with h5py.File(height, "w") as file:
        file["image"] = h5py.ExternalLink(str(tmp_path / "elsewhere.h5"), "image")
    with pytest.raises(ValueError, match="another file"):
        GamusHeightDataset(root, crop_size=None, split="train")[0]
