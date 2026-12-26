"""Heights that count from different zero levels, near Hyderabad, where the sea level models lie
about 77 m below the ellipsoid."""

import json

import numpy as np
import pytest
import rasterio
from PIL import Image

from src.datum import shift
from src.photo import read_photo
from src.pipeline import estimate, save
from src.terrain import Elevation, TerrainError, read_elevation
from tests.test_photo import picture, write_tiff
from tests.test_pipeline import Bright, HeightModel

EAST, NORTH = 230_000, 1_925_000  # UTM 44 N, 78.46 E 17.40 N
CORNER = rasterio.transform.from_origin(EAST - 500, NORTH + 500, 30, 30)
DOWN = float(shift("egm2008", "wgs84", 78.46, 17.40))  # about -77


@pytest.fixture
def model():
    return HeightModel(Bright(), pixel=0.5, name="bright")


@pytest.fixture
def photo(tmp_path):
    return read_photo(write_tiff(
        tmp_path / "photo.tif", picture(200, 240).transpose(2, 0, 1), crs="EPSG:32644",
        transform=rasterio.transform.from_origin(EAST, NORTH, 0.6, 0.6)))


def plain(tmp_path, name, height, crs="EPSG:32644"):
    return write_tiff(tmp_path / name, np.full((1, 40, 40), height, np.float32), crs=crs,
                      transform=CORNER)


def test_the_place_is_where_the_ellipsoid_matters():
    assert -80 < DOWN < -74


def test_a_file_that_names_its_zero_level_is_understood(tmp_path):
    for code, zero in (("3855", "egm2008"), ("5773", "egm96")):
        found = read_elevation(plain(tmp_path, f"{code}.tif", 500, f"EPSG:32644+{code}"))
        assert found.zero == zero and found.crs == rasterio.CRS.from_epsg(32644)
    assert read_elevation(plain(tmp_path, "none.tif", 500)).zero is None
    assert read_elevation(plain(tmp_path, "none.tif", 500), "wgs84").zero == "wgs84"


def test_an_elevation_file_above_the_ellipsoid_becomes_heights_above_sea(tmp_path, photo, model):
    """CartoDEM counts from the ellipsoid. 500 m above the sea is written there as about 423 m."""
    cartodem = read_elevation(plain(tmp_path, "c.tif", 500 + DOWN), "wgs84")
    result = estimate(photo, model, cartodem, datum="egm2008")
    assert abs(np.mean(result.surface) - 500) < 1 and abs(np.mean(result.coarse) - 500) < 0.1
    assert "EGM2008" in result.datum
    files = save(result, tmp_path / "out")
    with rasterio.open(files["surface"]) as file:
        assert file.tags()["vertical_datum"] == "EGM2008 geoid, EPSG:3855"
        assert file.crs == photo.crs
    assert json.loads(files["about"].read_text("utf-8"))["vertical_datum"] == "EPSG:3855"


def test_a_reference_with_another_zero_level_is_converted_before_scoring(tmp_path, photo, model):
    sea = read_elevation(plain(tmp_path, "sea.tif", 500), "egm2008")
    same = estimate(photo, model, sea).surface
    truth = Elevation(same + DOWN, photo.crs, photo.transform, "lidar.tif", zero="wgs84")
    result = estimate(photo, model, sea, reference=truth)
    assert result.scores["RMSE"] < 0.05
    assert np.allclose(result.reference, result.surface, atol=0.05)  # also in the 3D view
    assert any("lidar.tif" in note and "ellipsoid" in note for note in result.notes)


def test_a_reference_that_does_not_say_gets_a_hint_that_fits(tmp_path, photo, model):
    sea = read_elevation(plain(tmp_path, "sea.tif", 500), "egm2008")
    truth = Elevation(estimate(photo, model, sea).surface + DOWN, photo.crs, photo.transform,
                      "x.tif")
    result = estimate(photo, model, sea, reference=truth)
    assert result.scores["bias"] == pytest.approx(-DOWN, abs=0.1)  # nothing is changed silently
    assert any("ellipsoid" in note and "the reference (x.tif) does not say" in note
               for note in result.notes)


def test_a_small_difference_gets_no_such_hint(tmp_path, photo, model):
    sea = read_elevation(plain(tmp_path, "sea.tif", 500), "egm2008")
    truth = Elevation(estimate(photo, model, sea).surface + 6, photo.crs, photo.transform, "x.tif")
    notes = " ".join(estimate(photo, model, sea, reference=truth).notes)
    assert "does not say" in notes and "ellipsoid" not in notes


def test_a_zero_level_cannot_be_chosen_for_a_file_that_does_not_say(tmp_path, photo, model):
    with pytest.raises(TerrainError, match="does not say"):
        estimate(photo, model, read_elevation(plain(tmp_path, "a.tif", 500)), datum="egm96")


def test_a_national_zero_level_is_kept_and_named(tmp_path, photo, model):
    swiss = read_elevation(plain(tmp_path, "ch.tif", 500, "EPSG:32644+5728"))
    result = estimate(photo, model, swiss)
    assert swiss.zero is None and "LN02" in result.datum


def test_a_picture_without_a_place_ignores_the_choice(tmp_path, model):
    Image.fromarray(picture(60, 70)).save(tmp_path / "a.png")
    assert estimate(read_photo(tmp_path / "a.png"), model, datum="egm96").kind == "relative"


def test_an_elevation_file_that_does_not_say_is_mentioned_too(tmp_path, photo, model):
    """CartoDEM without a tag against SRTM heights: 77 m apart, and it was never said why."""
    silent = read_elevation(plain(tmp_path, "c.tif", 500 + DOWN))
    known = read_elevation(plain(tmp_path, "r.tif", 500), "egm96")
    notes = estimate(photo, model, silent, reference=known).notes
    assert any("c.tif" in n and "does not say" in n and "ellipsoid" in n for n in notes)


def test_after_points_the_plain_elevation_model_is_moved_as_well(tmp_path, photo, model):
    """Otherwise its score would only show that it counted from another zero level."""
    sea = read_elevation(plain(tmp_path, "sea.tif", 500), "egm2008")
    points = [(EAST + 10, NORTH - 10, 423.0)]
    truth = Elevation(estimate(photo, model, sea).surface + DOWN, photo.crs, photo.transform, "l")
    result = estimate(photo, model, sea, points=points, reference=truth)
    assert abs(result.baseline["bias"]) < 15 and abs(np.mean(result.coarse) - 423) < 15


def test_heights_above_ground_are_not_silently_scored_against_absolute_ones(photo, model):
    truth = Elevation(np.full((200, 240), 500, np.float32), photo.crs, photo.transform, "l.tif")
    notes = estimate(photo, model, reference=truth).notes
    assert any("above ground" in n and "absolute" in n for n in notes)
