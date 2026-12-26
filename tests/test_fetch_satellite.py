import json

import h5py
import numpy as np
import pytest
import rasterio

from scripts import fetch_satellite
from src.gamus_dataset import GamusHeightDataset


def tif(data):
    data = np.atleast_3d(data).transpose(2, 0, 1)
    with rasterio.io.MemoryFile() as memory:
        with memory.open(driver="GTiff", dtype=data.dtype, count=len(data),
                         height=data.shape[1], width=data.shape[2]) as file:
            file.write(data)
        return memory.read()


@pytest.fixture
def hub(monkeypatch):
    """A tiny copy of the dataset: one photo of Jacksonville and three of Atlanta."""
    heights = np.full((64, 64), 1234, np.uint16)
    heights[0] = 65535
    files = {}
    for name in ("train/JAX_a", "train/ATL_a", "val/ATL_b", "test/ATL_c"):
        files[f"{name}_RGB.j2k"] = tif(np.full((64, 64, 3), 9, np.uint8))
        files[f"{name}_AGL.tif"] = tif(heights)
        files[f"{name}_VFLOW.json"] = json.dumps({"scale": 0.01, "angle": np.pi / 2}).encode()
    monkeypatch.setattr(fetch_satellite, "list_files", lambda: sorted(files))
    monkeypatch.setattr(fetch_satellite, "read_file", files.__getitem__)
    return files


def test_photos_become_tiles_in_metres_with_their_lean(hub, tmp_path):
    fetch_satellite.main(["--out", str(tmp_path)])
    tiles = GamusHeightDataset(tmp_path, crop_size=None, split="train")
    assert tiles.sample_ids == ["JAX_a"]
    tile = tiles[0]
    assert not tile["mask"][0, 0].any() and tile["mask"][0, 1:].all()
    assert torch_close(tile["height"][0, 1:], 12.34)
    assert (tile["class"] == 255).all()  # this set does not tell what a pixel shows
    with h5py.File(tmp_path / "images/train/JAX_a_RGB.h5") as file:
        down, across = file["image"].attrs["lean"]
        # The set stores the way from roof to foot, as (cos, sin) for down and across.
        assert abs(down) < 1e-6 and across == pytest.approx(-1)
        assert 0.3 < file["image"].attrs["metres_per_pixel"] < 0.4


def torch_close(tensor, value):
    return bool((tensor - value).abs().max() < 0.006)


def test_atlanta_is_kept_for_validation_and_only_a_few_photos_of_it(hub, tmp_path):
    fetch_satellite.main(["--out", str(tmp_path), "--val", "2"])
    val = GamusHeightDataset(tmp_path, crop_size=None, split="val").sample_ids
    assert len(val) == 2 and all(name.startswith("ATL") for name in val)


def test_a_finished_photo_is_not_fetched_again(hub, tmp_path, monkeypatch):
    fetch_satellite.main(["--out", str(tmp_path)])
    monkeypatch.setattr(fetch_satellite, "read_file", lambda name: pytest.fail(name))
    fetch_satellite.main(["--out", str(tmp_path)])


def test_one_broken_photo_is_reported_and_does_not_stop_the_others(hub, tmp_path):
    hub["train/JAX_a_AGL.tif"] = b"cut off"
    with pytest.raises(SystemExit, match="1 of 4"):
        fetch_satellite.main(["--out", str(tmp_path)])
    assert len(GamusHeightDataset(tmp_path, crop_size=None, split="val")) == 3


def test_a_photo_without_a_known_lean_is_kept_without_one(hub, tmp_path):
    hub["train/JAX_a_VFLOW.json"] = b'{"scale": NaN, "angle": NaN}'
    fetch_satellite.main(["--out", str(tmp_path)])
    with h5py.File(tmp_path / "images/train/JAX_a_RGB.h5") as file:
        assert "lean" not in file["image"].attrs


def test_known_pixel_sizes_replace_the_estimate(hub, tmp_path):
    (tmp_path / "sizes.csv").write_text("id,city,gsd\na,JAX,0.41\n")
    fetch_satellite.main(["--out", str(tmp_path / "t"), "--sizes", str(tmp_path / "sizes.csv")])
    with h5py.File(tmp_path / "t/images/train/JAX_a_RGB.h5") as file:
        assert file["image"].attrs["metres_per_pixel"] == pytest.approx(0.41)


def test_the_pixel_size_grows_with_the_lean():
    straight, leaning = (fetch_satellite.estimate_pixel("JAX", lean) for lean in (0.0, 1.5))
    assert straight == pytest.approx(0.31, abs=0.005) and 0.35 < leaning < 0.4
    assert fetch_satellite.estimate_pixel("ATL", 0.0) == pytest.approx(0.46, abs=0.005)


def test_files_that_are_already_here_are_used_without_internet(hub, tmp_path, monkeypatch):
    """Computing nodes of a cluster often have no internet."""
    for name, raw in hub.items():
        (tmp_path / "raw" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "raw" / name).write_bytes(raw)
    (tmp_path / "raw/.cache").mkdir()
    for name in ("list_files", "read_file"):
        monkeypatch.setattr(fetch_satellite, name, lambda *_: pytest.fail("asked the internet"))
    fetch_satellite.main(["--out", str(tmp_path / "tiles"), "--raw", str(tmp_path / "raw")])
    assert GamusHeightDataset(tmp_path / "tiles", None, split="train").sample_ids == ["JAX_a"]


def test_the_work_can_be_shared_among_programs(hub, tmp_path):
    """Writing a tile keeps all threads of a program waiting, but not other programs."""
    for number in ("1/2", "2/2"):
        fetch_satellite.main(["--out", str(tmp_path / number[0]), "--val", "3", "--part", number])
    found = [{p.name for p in (tmp_path / n / "images").rglob("*.h5")} for n in "12"]
    assert len(found[0]) == len(found[1]) == 2 and not found[0] & found[1]
    for wrong in ("0/2", "3/2", "half"):
        with pytest.raises(SystemExit):
            fetch_satellite.main(["--out", str(tmp_path), "--part", wrong])
