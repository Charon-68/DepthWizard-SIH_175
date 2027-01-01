import io
import zipfile

import numpy as np
import pytest
import rasterio

from scripts import dfc_to_tiles
from src.gamus_dataset import GamusHeightDataset
from tests.test_evaluate import model_file


def tif(data):
    data = np.atleast_3d(data).transpose(2, 0, 1)
    with rasterio.io.MemoryFile() as memory:
        with memory.open(driver="GTiff", dtype=data.dtype, count=len(data), height=32, width=32,
                         transform=rasterio.Affine(0.5, 0, 0, 0, -0.5, 0)) as file:
            file.write(data)
        return memory.read()


@pytest.fixture
def archive(tmp_path):
    heights = np.zeros((32, 32), np.float32)
    heights[8:24, 8:24] = 12
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as file:
        for name in ("SV_NewDelhi_28.5750_77.0400", "SV_NewDelhi_28.5900_77.0400",
                     "SV_NewDelhi_28.6000_77.0400", "GF2_NewDelhi_28.5515_77.1209",
                     "SV_Rio_-22.9_-43.1", "SV_NewYork_40.73_-74.01"):
            file.writestr(f"rgb/{name}.tif", tif(np.full((32, 32, 3), 9, np.uint8)))
            file.writestr(f"dsm/{name}.tif", tif(heights))
    return tmp_path / "a.zip"


def test_only_the_inside_of_buildings_is_known(archive, tmp_path):
    """The set gives trees as 0 m, so a zero says nothing. Its building edges are smeared."""
    dfc_to_tiles.main([str(archive), "--out", str(tmp_path / "out")])
    tile = GamusHeightDataset(tmp_path / "out", crop_size=None, split="val")[0]
    known = tile["mask"][0]
    assert known[10:22, 10:22].all() and known.sum() == 12 * 12
    assert (tile["height"][0][known] == 12).all() and (tile["class"][0][known] == 3).all()
    assert (tile["class"][0][~known] == 255).all()


def test_new_delhi_is_split_by_blocks_and_new_york_stays_out(archive, tmp_path):
    dfc_to_tiles.main([str(archive), "--out", str(tmp_path / "out")])

    def names(split):
        return GamusHeightDataset(tmp_path / "out", crop_size=None, split=split).sample_ids
    assert names("val") == ["NewDelhi_SV_28.5900_77.0400"]
    assert names("closed") == ["NewDelhi_SV_28.6000_77.0400"]
    assert names("train") == ["NewDelhi_GF2_28.5515_77.1209", "NewDelhi_SV_28.5750_77.0400",
                              "Rio_SV_-22.9_-43.1"]


def test_one_city_alone_and_without_the_closed_block(archive, tmp_path):
    dfc_to_tiles.main([str(archive), "--out", str(tmp_path / "out"), "--city", "NewDelhi",
                       "--open-only"])
    assert not (tmp_path / "out/images/closed").exists()
    assert len(list((tmp_path / "out/images/train").iterdir())) == 2


def test_impossible_heights_are_unknown(archive, tmp_path):
    raw = io.BytesIO()
    heights = np.full((32, 32), 183, np.float32)
    with zipfile.ZipFile(raw, "w") as file:
        name = "GF2_NewDelhi_28.5515_77.1209"
        file.writestr(f"rgb/{name}.tif", tif(np.zeros((32, 32, 3), np.uint8)))
        file.writestr(f"dsm/{name}.tif", tif(heights))
    (tmp_path / "b.zip").write_bytes(raw.getvalue())
    dfc_to_tiles.main([str(tmp_path / "b.zip"), "--out", str(tmp_path / "out")])
    assert not GamusHeightDataset(tmp_path / "out", crop_size=None, split="train")[0]["mask"].any()


def test_a_network_can_tell_what_lies_between_the_buildings(archive, tmp_path):
    """With buildings alone, a network learns to lift the streets as well (run D3)."""
    flat = model_file(tmp_path / "flat.safetensors", -9)  # says about 0 m everywhere
    dfc_to_tiles.main([str(archive), "--out", str(tmp_path / "out"), "--city", "NewDelhi",
                       "--between", str(flat), "--device", "cpu"])
    tile = GamusHeightDataset(tmp_path / "out", crop_size=None, split="train")[0]
    known, height = tile["mask"][0], tile["height"][0]
    assert (height[10:22, 10:22] == 12).all()
    assert known[:6].all() and known[26:].all() and height[:6].abs().max() < 0.1
    assert not known[6:10, 6:26].any()  # the smeared edge, inside and outside
    assert (tile["class"][0][:6] == 255).all()
    closer = GamusHeightDataset(tmp_path / "out", crop_size=None, split="val")[0]
    assert closer["mask"].sum() == 12 * 12  # only for learning, a score needs real heights
