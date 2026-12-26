import csv
import json

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin

from src.buildings import find_buildings, write_buildings
from src.photo import Photo

UTM = CRS.from_epsg(32646)  # Imphal
ROOF, GRASS, CROWN = (190, 190, 190), (70, 95, 60), (45, 75, 35)


def scene(pixel=0.5, crs=UTM, transform=None, size=240):
    """Two grey roofs with things on them, and a crown as tall as they are, on grass."""
    rng = np.random.default_rng(0)
    rgb = np.full((size, size, 3), GRASS, np.int16) + rng.integers(-3, 4, (size, size, 1))
    above = np.zeros((size, size), np.float32)
    k = 0.5 / pixel
    for (top, left, down, across), colour, height in (
            ((30, 40, 40, 60), ROOF, 9.0), ((140, 60, 30, 30), ROOF, 15.0),
            ((140, 150, 40, 40), CROWN, 12.0)):
        here = np.s_[int(top * k):int((top + down) * k), int(left * k):int((left + across) * k)]
        above[here] = height
        rgb[here] = colour
        if colour == ROOF:  # edges, shadows and machines make a roof rougher than a crown
            rows = np.arange(rgb[here].shape[0])
            rgb[here][(rows / k).astype(int) % 6 == 0] -= 90
    rgb = rgb.clip(0, 255).astype(np.uint8)
    if crs and not transform:
        transform = from_origin(300000, 2750000, pixel, pixel)
    return Photo(rgb, np.ones(above.shape, bool), pixel and (pixel, pixel), crs, transform), above


def test_each_roof_is_one_entry_with_its_height_area_and_place():
    photo, above = scene()
    found = find_buildings(photo, above, above + 780)
    assert [round(b.height) for b in found] == [9, 15]  # from top to bottom of the photo
    low, high = found
    assert low.area == pytest.approx(40 * 60 / 4, rel=0.1)
    assert (low.ground, low.top) == pytest.approx((780, 789), abs=0.5)
    assert (high.x, high.y) == pytest.approx((300000 + 75 / 2, 2750000 - 155 / 2), abs=1.5)
    assert not low.cut


def test_a_crown_as_tall_as_a_house_is_left_out():
    photo, above = scene()
    assert not [b for b in find_buildings(photo, above) if round(b.height) == 12]


def test_a_tree_beside_a_house_is_not_a_part_of_it():
    photo, above = scene()
    photo.rgb[30:70, 100:150], above[30:70, 100:150] = CROWN, 9
    first = find_buildings(photo, above)[0]
    assert first.area == pytest.approx(600, rel=0.2)  # with the tree it would be 1,100


def test_a_place_that_only_may_be_a_roof_is_left_out(monkeypatch):
    photo, above = scene()
    for score, count in ((0.5, 3), (-0.5, 0)):  # the two roofs and the crown, or none
        monkeypatch.setattr("src.buildings.WEIGHTS", (0,) * 14 + (score,))
        assert len(find_buildings(photo, above)) == count


def test_a_finer_photo_gives_the_same_list():
    coarse, fine = (find_buildings(*scene(pixel, size=int(120 / pixel))) for pixel in (0.5, 0.25))
    assert len(coarse) == len(fine) == 2
    for one, other in zip(coarse, fine, strict=True):
        assert other.height == pytest.approx(one.height, abs=0.3)
        assert other.area == pytest.approx(one.area, rel=0.1)


def test_a_roof_at_the_edge_of_the_photo_says_that_it_is_cut():
    photo, above = scene()
    photo = Photo(photo.rgb[45:], photo.valid[45:], photo.pixel, photo.crs,
                  photo.transform @ Affine.translation(0, 45))
    assert [b.cut for b in find_buildings(photo, above[45:])] == [True, False]


def test_a_turned_photo_puts_the_outline_in_the_right_place():
    turned = from_origin(300000, 2750000, 0.5, 0.5) @ Affine.rotation(30)
    photo, above = scene(transform=turned)
    high = find_buildings(photo, above)[1]
    assert (high.x, high.y) == pytest.approx(turned * (75, 155), abs=1.5)
    ring = np.array(high.outline[0])
    assert np.hypot(*(ring - (high.x, high.y)).T).max() < 13  # half the diagonal is 10.6 m


@pytest.mark.parametrize("change", ["flat", "empty", "coarse"])
def test_nothing_to_list_is_an_empty_list(change):
    photo, above = scene()
    if change == "flat":
        above[:] = 0
    if change == "empty":
        photo.valid[:] = False
        above[:] = np.nan
    if change == "coarse":  # a house is a few pixels: no outline can be trusted
        photo.pixel = (2.5, 2.5)
    assert find_buildings(photo, above) == []


def test_the_files_open_in_a_map_and_in_a_table(tmp_path):
    photo, above = scene()
    found = find_buildings(photo, above, above + 780, spread=np.full(above.shape, 1.2))
    files = write_buildings(found, photo, tmp_path)
    shapes = json.loads(files["buildings_map"].read_text("utf-8"))
    assert shapes["type"] == "FeatureCollection" and len(shapes["features"]) == 2
    first = shapes["features"][0]
    ring = first["geometry"]["coordinates"][0]
    assert first["geometry"]["type"] == "Polygon" and ring[0] == ring[-1]
    assert all(90 < lon < 95 and 24 < lat < 26 for lon, lat in ring)  # longitude comes first
    turn = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:], strict=False))
    assert turn > 0  # the outer ring runs against the clock, as the standard asks
    with open(files["buildings_table"], encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["number"] for row in rows] == ["1", "2"]
    assert float(rows[0]["height_m"]) == first["properties"]["height_m"]
    assert float(rows[0]["height_m"]) == pytest.approx(9, abs=0.3)
    assert float(rows[0]["probable_error_m"]) == pytest.approx(1.2)


def test_a_photo_without_a_place_gives_a_table_with_pixels_and_no_map(tmp_path):
    photo, above = scene(crs=None)
    files = write_buildings(find_buildings(photo, above), photo, tmp_path)
    assert list(files) == ["buildings_table"]
    with open(files["buildings_table"], encoding="utf-8-sig", newline="") as file:
        row = next(csv.DictReader(file))
    assert float(row["pixel_across"]) == pytest.approx(70, abs=2) and "longitude" not in row


def test_a_photo_without_a_scale_gives_nothing(tmp_path):
    photo, above = scene(crs=None)
    photo.pixel = None
    assert find_buildings(photo, above) == []
