from itertools import permutations

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform as change_coordinates

from src.datum import (
    DATUMS,
    FILE,
    SPARE,
    DatumError,
    _around_the_world,
    datum_of,
    geoid,
    shift,
    shift_on_grid,
)

# Test points published by the NGA, which made both models (latitude, longitude, metres). The files
# lay under earth-info.nga.mil/GandG/wgs84/gravitymod/ and are kept by web.archive.org.
# EGM96: egm96/input.dat and egm96/outintpt.dat, for the 15-minute grid.
NGA_EGM96 = [(38.628155, 269.779155, -31.628), (-14.621217, 305.021114, -2.969),
             (46.874319, 102.448729, -43.575), (-23.617446, 133.874712, 15.871),
             (38.625473, 359.9995, 50.066), (-0.466744, 0.0023, 17.329)]
# EGM2008: egm2008/INPUT.DAT and egm2008/OUTPUT3.DAT.
NGA_EGM2008 = [(37, 241, -26.151), (37, -119, -26.151), (36, 242.983333, -29.171),
               (90, 0, 14.899), (-90, 359.983333, -30.150), (-90, 0, -30.150)]
# From the public calculator GeoidEval (geographiclib.sourceforge.io/cgi-bin/GeoidEval), which
# has its own finer grids and its own interpolation: latitude, longitude, EGM2008, EGM96.
INDIA = {"Chennai": (13.0827, 80.2707, -92.0261, -92.2346),
         "Kanyakumari": (8.0883, 77.5385, -98.2360, -98.5736),
         "Delhi": (28.6139, 77.2090, -52.5409, -52.6085),
         "Leh": (34.1526, 77.5771, -24.3282, -23.7135),
         "Mount Everest": (27.9881, 86.9250, -28.4939, -28.7408),
         "Mumbai": (19.0760, 72.8777, -67.6745, -68.3975),
         "Ganges delta": (23.0, 88.0, -57.3298, -57.1530),
         "Nilgiri hills": (11.38, 76.62, -88.1027, -90.9222)}
DATE_LINE = [(10, 179.99, 12.8734, 12.6928), (10, -179.99, 12.8319, 12.6758)]


def test_egm96_at_the_published_test_points():
    lat, lon, published = np.array(NGA_EGM96).T
    assert geoid("egm96", lon, lat) == pytest.approx(published, abs=0.05)


def test_egm2008_at_the_published_test_points():
    """These lie outside India, where our grid is coarser."""
    lat, lon, published = np.array(NGA_EGM2008).T
    assert geoid("egm2008", lon, lat) == pytest.approx(published, abs=0.2)


@pytest.mark.parametrize("place", INDIA)
def test_both_models_in_india_against_another_calculator(place):
    lat, lon, egm2008, egm96 = INDIA[place]
    assert geoid("egm2008", lon, lat) == pytest.approx(egm2008, abs=0.1)
    assert geoid("egm96", lon, lat) == pytest.approx(egm96, abs=0.1)
    assert shift("egm96", "egm2008", lon, lat) == pytest.approx(egm96 - egm2008, abs=0.1)


def test_in_southern_india_heights_above_the_ellipsoid_are_the_smaller_ones():
    """A beach is 0 m above the sea, and GPS shows about -98 m there."""
    lat, lon, *_ = INDIA["Kanyakumari"]
    assert 0 + shift("egm2008", "wgs84", lon, lat) == pytest.approx(-98.2, abs=0.2)
    assert 0 + shift("egm96", "wgs84", lon, lat) == pytest.approx(-98.6, abs=0.2)
    assert -98.2 + shift("wgs84", "egm2008", lon, lat) == pytest.approx(0, abs=0.2)


def test_there_and_back_and_the_way_round_give_the_same_height():
    lon, lat = np.meshgrid(np.linspace(-180, 180, 37), np.linspace(-90, 90, 19))
    for a, b, c in permutations(DATUMS):
        there = shift(a, b, lon, lat)
        assert np.abs(there).max() > 1
        np.testing.assert_allclose(there + shift(b, a, lon, lat), 0, atol=1e-9)
        np.testing.assert_allclose(there + shift(b, c, lon, lat), shift(a, c, lon, lat), atol=1e-9)
    for name in DATUMS:
        assert (shift(name, name, lon, lat) == 0).all()


@pytest.mark.parametrize("model", ["egm2008", "egm96"])
def test_longitudes_go_round_without_a_step(model):
    lat = np.linspace(-90, 90, 721)
    for one, other in ((-180, 180), (0, 360), (-77.3, 282.7), (77.3, 437.3)):
        np.testing.assert_allclose(geoid(model, one, lat), geoid(model, other, lat), atol=1e-6)
    for seam in (-180, 0, 180, 360):
        step = geoid(model, seam + 1e-6, lat) - geoid(model, seam - 1e-6, lat)
        assert np.abs(step).max() < 1e-3


def test_both_sides_of_the_date_line_against_another_calculator():
    for lat, lon, egm2008, egm96 in DATE_LINE:
        assert geoid("egm2008", lon, lat) == pytest.approx(egm2008, abs=0.1)
        assert geoid("egm96", lon, lat) == pytest.approx(egm96, abs=0.1)


@pytest.mark.parametrize("model", ["egm2008", "egm96"])
@pytest.mark.parametrize("pole", [-90, 90])
def test_a_pole_is_one_place_and_the_surface_is_smooth_there(model, pole):
    lon = np.linspace(-180, 360, 100)
    there = geoid(model, lon, pole)
    assert np.ptp(there) < 1e-6
    assert np.abs(geoid(model, lon, pole * (1 - 1e-7)) - there).max() < 1e-3


def test_past_a_pole_comes_the_opposite_longitude():
    world = np.arange(5 * 8).reshape(5, 8)
    wide = _around_the_world(world)
    assert (wide[SPARE:-SPARE, SPARE:-SPARE] == world).all()
    assert wide[SPARE - 1, SPARE] == world[1, 4] and wide[-SPARE, SPARE + 1] == world[-2, 5]
    assert wide[SPARE, SPARE - 1] == world[0, 7] and wide[SPARE, -SPARE] == world[0, 0]


def test_the_finer_part_around_india_joins_the_rest_of_the_world():
    along = np.linspace(-1, 1, 2001) * 1e-6
    for lon, lat in ((64 + 1 / 12, 20), (100 - 2 / 12, 20), (80, 4 + 2 / 12), (80, 40 - 1 / 12)):
        for wide, high in ((1, 0), (0, 1)):
            line = geoid("egm2008", lon + wide * along, lat + high * along)
            assert np.ptp(line) < 0.6


def test_shapes_follow_the_input():
    assert geoid("egm96", 77.0, 28.0).shape == ()
    assert geoid("wgs84", [77, 78], 28).tolist() == [0, 0]
    assert shift("egm96", "egm2008", np.zeros((3, 1)), np.zeros(4)).shape == (3, 4)


def test_a_place_that_is_not_on_earth_has_no_height():
    odd = geoid("egm2008", [np.nan, 77, np.inf, 77, 77], [28, np.nan, 28, 90.5, 28])
    assert np.isnan(odd).tolist() == [True, True, True, True, False]


def test_an_unknown_name_is_refused():
    for call in (lambda: geoid("msl", 77, 28), lambda: shift("egm96", "EGM 2008", 77, 28),
                 lambda: shift("msl", "msl", 77, 28)):
        with pytest.raises(DatumError, match="egm2008, egm96, wgs84"):
            call()


def at_every_pixel(start, end, crs, transform, shape):
    rows, columns = np.mgrid[0:shape[0], 0:shape[1]] + 0.5
    x, y = transform @ (columns.ravel(), rows.ravel())
    lon, lat = change_coordinates(crs, "EPSG:4326", x, y)
    return shift(start, end, np.array(lon), np.array(lat)).reshape(shape)


@pytest.mark.parametrize("crs, transform, shape", [
    ("EPSG:32643", from_origin(780_000, 1_260_000, 30, 30), (300, 200)),  # hills in the south
    ("EPSG:32643+5773", from_origin(700_000, 3_800_000, 200, 200), (250, 300)),  # Himalaya
    ("EPSG:32644", from_origin(400_000, 1_450_000, 0.5, 0.5), (120, 90)),  # one small photo
    ("EPSG:4326", from_origin(77, 32, 1 / 360, 1 / 360), (360, 360)),  # a tile in degrees
    ("EPSG:32601", from_origin(100_000, 1_100_000, 500, 500), (200, 300)),  # over the date line
    ("EPSG:32643", rasterio.Affine(20, 9, 5e5, 9, -20, 3.4e6), (150, 250)),  # a turned photo
    ("EPSG:32643", from_origin(500_000, 3_400_000, 5000, 5000), (1, 7)),  # one row
])
def test_a_raster_gets_the_shift_of_each_pixel(crs, transform, shape):
    found = shift_on_grid("egm96", "egm2008", CRS.from_user_input(crs), transform, shape)
    assert found.dtype == np.float32 and found.shape == shape
    exact = at_every_pixel("egm96", "egm2008", crs, transform, shape)
    assert np.abs(found - exact).max() < 0.01


def test_a_large_raster_is_right_in_its_corners():
    place, shape = from_origin(700_000, 3_500_000, 30, 30), (4000, 4000)
    found = shift_on_grid("wgs84", "egm2008", CRS.from_epsg(32643), place, shape)
    assert found.shape == shape and found.dtype == np.float32
    for row, column in ((0, 0), (0, 3999), (3999, 0), (3999, 3999), (1777, 2333)):
        x, y = place @ (column + 0.5, row + 0.5)
        (lon,), (lat,) = change_coordinates("EPSG:32643", "EPSG:4326", [x], [y])
        assert found[row, column] == pytest.approx(shift("wgs84", "egm2008", lon, lat), abs=0.01)


def test_a_raster_without_usable_coordinates_is_refused():
    with pytest.raises(DatumError, match="no coordinates"):
        shift_on_grid("egm96", "wgs84", None, from_origin(0, 0, 1, 1), (10, 10))
    with pytest.raises(DatumError, match="cannot be used"):
        shift_on_grid("egm96", "wgs84", CRS.from_epsg(32643), from_origin(1e12, 1e12, 1, 1),
                      (10, 10))


NAMED = [("EPSG:4326", None), ("EPSG:32643", None), ("EPSG:32643+3855", "egm2008"),
         ("EPSG:32643+5773", "egm96"), ("EPSG:4979", "wgs84"), ("EPSG:4326+5773", "egm96"),
         ("EPSG:9518", "egm2008"), ("EPSG:3855", "egm2008"), ("EPSG:32643+4979", "wgs84"),
         ('LOCAL_CS["drawing",UNIT["metre",1]]', None),
         ("+proj=utm +zone=43 +datum=WGS84 +geoidgrids=egm96_15.gtx +vunits=m", "egm96"),
         ("+proj=longlat +datum=WGS84 +geoidgrids=us_nga_egm08_25.tif", "egm2008")]


@pytest.mark.parametrize("name, datum", NAMED)
def test_the_coordinate_system_names_its_zero_level(name, datum):
    assert datum_of(CRS.from_user_input(name)) == datum


def test_no_coordinate_system_names_no_zero_level():
    assert datum_of(None) is None
    assert datum_of(CRS()) is None


@pytest.mark.parametrize("name, datum", [n for n in NAMED if n[0].startswith("EPSG:32643")])
def test_the_zero_level_survives_in_a_file(tmp_path, name, datum):
    with rasterio.open(tmp_path / "dem.tif", "w", driver="GTiff", count=1, height=2, width=2,
                       dtype="float32", crs=name, transform=from_origin(5e5, 2e6, 30, 30)) as file:
        file.write(np.zeros((1, 2, 2), np.float32))
    with rasterio.open(tmp_path / "dem.tif") as file:
        assert datum_of(file.crs) == datum


@pytest.mark.parametrize("name, said", [
    ("EPSG:2056+5728", "LN02 height"), ("EPSG:2154+5720", "NGF-IGN69 height"),
    ("EPSG:4326+5798", "EGM84 height"), ("EPSG:4326+6360", "US survey foot"),
    ("EPSG:4937", "ETRS89")])
def test_another_zero_level_is_refused_by_name(name, said):
    with pytest.raises(DatumError, match=said):
        datum_of(CRS.from_user_input(name))


def test_the_data_file_is_small_and_says_where_it_is_from():
    assert FILE.stat().st_size < 3_000_000
    with rasterio.open(FILE) as file:
        assert "Public Domain" in file.tags()["TIFFTAG_COPYRIGHT"]
