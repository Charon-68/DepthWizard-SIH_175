import zipfile

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts import hongkong_to_tiles
from src.gamus_dataset import GamusHeightDataset

WEST, NORTH = 834_000, 820_600


def put(path, data, pixel, west=WEST, north=NORTH, nodata=None):
    """A GeoTIFF alone in a zip, as Hong Kong gives them."""
    data = np.atleast_3d(data.T).T
    inside = path.with_suffix(".tif")
    inside.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(inside, "w", driver="GTiff", count=len(data), height=data.shape[1],
                       width=data.shape[2], dtype=data.dtype, crs="EPSG:2326", nodata=nodata,
                       transform=from_origin(west, north, pixel, pixel)) as file:
        file.write(data)
    with zipfile.ZipFile(path, "w") as file:
        file.write(inside, f"folder/{inside.name}")
    inside.unlink()


@pytest.fixture
def district(tmp_path):
    """Two sheets side by side, 75 x 60 m. A tower of 90 m stands in the first one."""
    folder = tmp_path / "raw" / "T1"
    photo = np.full((3, 300, 750), 60, np.uint8)
    photo[:, 100:150, 50:100] = 200  # the roof, 10 m wide
    put(folder / "photo.zip", photo, 0.2)
    for column, sheet in enumerate(("1A", "1B")):
        ground = np.full((120, 150), 5, np.float32)
        surface = ground.copy()
        if sheet == "1A":
            surface[40:60, 20:40] = 95
            surface[100:, :] = ground[110:, :10] = -9999  # the sea was not measured
            surface[0, 0] = 4.8  # noise of the laser: below the ground
        for kind, data in (("dsm", surface), ("dtm", ground)):
            put(folder / kind / f"{sheet}.zip", data, 0.5, WEST + 75 * column, nodata=-9999)
    return folder


def convert(district, out, *more):
    hongkong_to_tiles.main([str(district), "--out", str(out), *more])
    return {t["sample_id"]: t for t in GamusHeightDataset(out, crop_size=None)}


def test_each_laser_sheet_becomes_a_tile_with_its_photo(district, tmp_path):
    tiles = convert(district, tmp_path / "tiles")
    assert set(tiles) == {"HK_1A", "HK_1B"}
    tower = tiles["HK_1A"]
    assert tower["metres_per_pixel"] == 0.5
    assert tower["height"][0, 40:60, 20:40].min() == pytest.approx(90)  # above the ground
    assert tower["image"][:, 42:58, 22:38].min() > tower["image"][:, 70:90].max()  # its roof
    assert tower["height"][tower["mask"]].min() == 0 and tiles["HK_1B"]["height"].max() == 0


def test_what_the_laser_did_not_measure_is_not_taught(district, tmp_path):
    mask = convert(district, tmp_path / "tiles")["HK_1A"]["mask"][0]
    assert not mask[100:].any() and mask[:100].all()


def test_sheets_can_be_left_out_or_kept_for_testing(district, tmp_path):
    assert set(convert(district, tmp_path / "a", "--leave-out", "1A")) == {"HK_1B"}
    hongkong_to_tiles.main([str(district), "--out", str(tmp_path / "b"), "--split", "val"])
    assert len(GamusHeightDataset(tmp_path / "b", crop_size=None, split="val")) == 2


def test_a_sheet_beside_the_photo_or_half_loaded_is_refused(district, tmp_path):
    put(district / "dsm" / "1C.zip", np.zeros((120, 150), np.float32), 0.5, WEST + 150)
    with pytest.raises(SystemExit, match="1C.*ground"):
        convert(district, tmp_path / "a")
    put(district / "dtm" / "1C.zip", np.zeros((120, 150), np.float32), 0.5, WEST + 150)
    with pytest.raises(SystemExit, match="1C.*photo"):
        convert(district, tmp_path / "b")
