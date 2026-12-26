import io
import tarfile
import tracemalloc

import h5py
import numpy as np
import pytest
import rasterio

from scripts import fetch_geonrw
from src.gamus_dataset import GamusHeightDataset

FIELD, FOREST, TOWN, HOUSE = 3, 1, 4, 10


def hill(size=200):
    """Ground that climbs 20 m in every 100 m, as in the south of the region."""
    rows, columns = np.mgrid[:size, :size]
    return (150 + 0.2 * rows + 0.05 * columns).astype(np.float32)


def test_heights_above_a_sloping_ground_are_found():
    ground, classes = hill(), np.full((200, 200), FIELD)
    surface = ground.copy()
    classes[60:80, 60:85], surface[60:80, 60:85] = HOUSE, ground[60:80, 60:85] + 9
    classes[120:150, 100:130], surface[120:150, 100:130] = FOREST, ground[120:150, 100:130] + 25
    above = fetch_geonrw.above_ground(surface, classes)
    assert np.isfinite(above).all()
    assert np.abs(above[60:80, 60:85] - 9).max() < 0.7
    assert np.abs(above[120:150, 100:130] - 25).max() < 1
    assert np.abs(above[classes == FIELD]).max() < 0.7


def test_deep_inside_a_forest_nothing_is_claimed():
    """There the ground is not visible, and the nearest field says little about it."""
    ground, classes = hill(400), np.full((400, 400), FOREST)
    classes[:, :40] = FIELD
    above = fetch_geonrw.above_ground(ground + 20 * (classes == FOREST), classes)
    assert np.isfinite(above[:, :80]).all() and np.isnan(above[:, 200:]).all()


def test_trees_between_houses_do_not_lift_the_ground():
    ground, classes = hill(), np.full((200, 200), TOWN)
    surface = ground.copy()
    surface[::3, ::2] += 12  # crowns over a sixth of the ground
    above = fetch_geonrw.above_ground(surface, classes)
    assert np.abs(above[1::3]).max() < 2.5 and np.abs(above[::3, ::2] - 12).max() < 2.5


def test_classes_become_those_of_gamus_and_doubtful_ones_unknown():
    classes = np.array([[FOREST, HOUSE, 9, TOWN, TOWN, 2, 0]])
    above = np.array([[20, 9, 0, 0.2, 8, 0, 0]])
    assert fetch_geonrw.gamus_classes(classes, above).tolist() == [[6, 3, 5, 1, 255, 4, 255]]


def pack(path, tiles):
    def encode(data):
        with rasterio.io.MemoryFile() as memory:
            data = np.atleast_3d(data).transpose(2, 0, 1)
            with memory.open(driver="GTiff", dtype=data.dtype, count=len(data),
                             height=data.shape[1], width=data.shape[2]) as file:
                file.write(data)
            return memory.read()
    field = np.full((200, 200), FIELD, np.uint8)
    with tarfile.open(path, "w:gz") as archive:
        for kind, data in (("dem.tif", hill()), ("seg.tif", field),  # mixed up, as in the real one
                           ("rgb.jp2", np.full((200, 200, 3), 7, np.uint8))):
            for name in tiles:
                raw = encode(data)
                info = tarfile.TarInfo(f"{name}_{kind}")
                info.size = len(raw)
                archive.addfile(info, io.BytesIO(raw))


def test_the_archive_becomes_tiles_of_one_metre(tmp_path):
    names = [f"aachen/{x}_5628" for x in range(4)] + ["./neuss/1_2", "neuss/2_2"]
    pack(tmp_path / "nrw.tar.gz", names)
    fetch_geonrw.main(["--archive", str(tmp_path / "nrw.tar.gz"), "--out", str(tmp_path / "t"),
                       "--train", "2", "--val", "1"])
    train = GamusHeightDataset(tmp_path / "t", crop_size=None, split="train")
    val = GamusHeightDataset(tmp_path / "t", crop_size=None, split="val")
    assert len(train) == 2 and all(n.startswith("NRW_aachen-") for n in train.sample_ids)
    assert len(val) == 1 and val.sample_ids[0].startswith("NRW_neuss-")
    tile = train[0]
    assert tile["metres_per_pixel"] == 1.0 and tile["mask"].all()
    assert tile["height"].max() < 0.7 and set(tile["class"].unique().tolist()) == {1}


def test_waiting_files_are_kept_on_disk_and_not_in_memory(tmp_path):
    """The parts of a tile lie gigabytes apart. All that wait would not fit in memory."""
    names = [f"aachen/{x}_5628" for x in range(40)]
    pack(tmp_path / "nrw.tar.gz", names)
    command = ["--archive", str(tmp_path / "nrw.tar.gz"), "--val", "0", "--train"]
    peaks = []
    for count in ("2", "40"):
        tracemalloc.start()
        fetch_geonrw.main([*command, count, "--out", str(tmp_path / count)])
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] < peaks[0] + 2e6  # the 38 others have 6 MB of heights
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2", "40", "nrw.tar.gz"]


def test_several_processes_make_the_same_tiles_as_one(tmp_path):
    names = [f"aachen/{x}_5628" for x in range(5)] + ["neuss/1_2"]
    pack(tmp_path / "nrw.tar.gz", names)
    for workers in ("1", "3"):
        fetch_geonrw.main(["--archive", str(tmp_path / "nrw.tar.gz"), "--workers", workers,
                           "--out", str(tmp_path / workers), "--train", "4", "--val", "1"])
    files = sorted(p.relative_to(tmp_path / "1") for p in (tmp_path / "1").rglob("*.h5"))
    assert len(files) == 15
    assert files == sorted(p.relative_to(tmp_path / "3") for p in (tmp_path / "3").rglob("*.h5"))
    for file in files:
        with h5py.File(tmp_path / "1" / file) as one, h5py.File(tmp_path / "3" / file) as three:
            for key in one:
                np.testing.assert_array_equal(one[key][()], three[key][()])
    assert not [p for p in tmp_path.iterdir() if p.is_dir() and p.name not in ("1", "3")]


def test_a_missing_archive_is_explained(tmp_path):
    with pytest.raises(SystemExit, match="--download"):
        fetch_geonrw.main(["--archive", str(tmp_path / "nothing.tar.gz"), "--out", str(tmp_path)])
