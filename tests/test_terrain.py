import socket
import time

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src import terrain
from src.photo import Photo
from src.terrain import (
    Elevation,
    TerrainError,
    absolute_heights,
    adjust_to_points,
    read_elevation,
    read_points,
    write_geotiff,
)

SIDE, PIXEL = 600, 0.6
PLACE = from_origin(500_000, 2_000_000, PIXEL, PIXEL)


def scene():
    """A hillside with houses on it, and the 30 m elevation model that a satellite would give."""
    rows, cols = np.mgrid[0:SIDE + 400, 0:SIDE + 400] * PIXEL
    ground = 200 + 0.15 * cols + 12 * np.sin(rows / 90)
    houses = np.zeros_like(ground)
    for r in range(60, 940, 110):
        for c in range(40, 940, 90):
            houses[r:r + 40, c:c + 30] = 9
    surface = ground + houses
    cells = surface.reshape(20, 50, 20, 50).mean((1, 3))  # 50 pixels are 30 m
    outer = from_origin(500_000 - 200 * PIXEL, 2_000_000 + 200 * PIXEL, 30, 30)
    inner = np.s_[200:200 + SIDE, 200:200 + SIDE]
    coarse = Elevation(cells.astype(np.float32), rasterio.CRS.from_epsg(32643), outer, "test")
    return surface[inner], houses[inner], coarse


def photo(shape=(SIDE, SIDE), valid=None, transform=PLACE):
    return Photo(np.zeros((*shape, 3), np.uint8),
                 np.ones(shape, bool) if valid is None else valid, (PIXEL, PIXEL),
                 rasterio.CRS.from_epsg(32643), transform)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def test_perfect_heights_and_a_coarse_model_give_the_true_surface():
    truth, houses, coarse = scene()
    alone = absolute_heights(photo(), np.zeros_like(houses), coarse)
    both = absolute_heights(photo(), houses, coarse)
    assert rmse(alone, truth) > 2.5
    assert rmse(both, truth) < 0.6 * rmse(alone, truth)


def test_the_large_shape_stays_that_of_the_elevation_model():
    """Even heights that are far too tall must not move the average of the ground."""
    truth, houses, coarse = scene()
    wrong = absolute_heights(photo(), houses * 3 + 25, coarse)
    alone = absolute_heights(photo(), np.zeros_like(houses), coarse)
    assert abs(np.mean(wrong - alone)) < 0.5


def test_holes_in_photo_and_elevation_do_not_spread():
    truth, houses, coarse = scene()
    valid = np.ones((SIDE, SIDE), bool)
    valid[:100] = False
    above = np.where(valid, houses, np.nan)
    result = absolute_heights(photo(valid=valid), above, coarse)
    assert np.isnan(result[:100]).all() and np.isfinite(result[100:]).all()
    coarse.heights[6, 6] = np.nan  # one cell without data is filled from its neighbours
    again = absolute_heights(photo(), houses, coarse)
    assert np.isfinite(again).all() and rmse(again, truth) < 4


def test_an_elevation_model_of_another_place_is_refused():
    _, houses, coarse = scene()
    away = photo(transform=from_origin(700_000, 2_000_000, PIXEL, PIXEL))
    with pytest.raises(TerrainError, match="does not cover"):
        absolute_heights(away, houses, coarse)


def test_points_move_and_tilt_the_result_onto_measured_heights():
    truth, houses, coarse = scene()
    coarse.heights += 14 + np.linspace(0, 6, 20)[None]  # an elevation model with another zero
    result = absolute_heights(photo(), houses, coarse)
    rng = np.random.default_rng(0)
    rows, cols = rng.integers(20, 580, (2, 12))
    points = [(*(PLACE @ (c + 0.5, r + 0.5)), truth[r, c]) for r, c in zip(rows, cols, strict=True)]
    points[3] = (*points[3][:2], points[3][2] + 60)  # one typing mistake
    fixed, note = adjust_to_points(photo(), result, points)
    assert rmse(result, truth) > 10 and rmse(fixed, truth) < 3
    assert "12 points" in note
    one, _ = adjust_to_points(photo(), result, points[:1])
    assert abs(np.median(one - truth)) < 5


def test_points_outside_the_photo_are_refused():
    truth, _, _ = scene()
    with pytest.raises(TerrainError, match="inside the photo"):
        adjust_to_points(photo(), truth, [(0, 0, 5)])


def test_points_are_read_from_a_table(tmp_path):
    path = tmp_path / "points.csv"
    path.write_text("x,y,height\n500100,1999900,212.5\n500200,1999800,215\n")
    assert read_points(path, photo())[0] == (500100, 1999900, 212.5)
    path.write_text("lat,lon,height\n18.087,75.0009,212.5\n")
    x, y, _ = read_points(path, photo())[0]
    assert 500_000 < x < 500_200 and 1_999_500 < y < 2_000_500
    path.write_text("a,b\n1,2\n")
    with pytest.raises(TerrainError, match="x,y,height"):
        read_points(path, photo())


def test_written_file_opens_with_coordinates_and_the_same_heights(tmp_path):
    truth, _, _ = scene()
    truth = truth.astype(np.float32)
    truth[0, :5] = np.nan
    write_geotiff(tmp_path / "dsm.tif", truth, photo(), "surface heights", "EGM2008")
    with rasterio.open(tmp_path / "dsm.tif") as file:
        assert file.crs.to_epsg() == 32643 and file.transform == PLACE
        assert file.units == ("metre",) and "EGM2008" in file.tags()["heights"]
        got = file.read(1, masked=True)
    assert got.mask[0, :5].all() and got.mask.sum() == 5
    assert np.allclose(got.filled(0)[1:], truth[1:])
    again = read_elevation(tmp_path / "dsm.tif")
    assert np.isnan(again.heights[0, 0]) and again.crs.to_epsg() == 32643


def test_a_file_without_coordinates_is_no_elevation_model(tmp_path):
    write_geotiff(tmp_path / "flat.tif", np.zeros((40, 40), np.float32),
                  Photo(np.zeros((40, 40, 3), np.uint8), np.ones((40, 40), bool)), "relative", "")
    with pytest.raises(TerrainError, match="no coordinates"):
        read_elevation(tmp_path / "flat.tif")
    (tmp_path / "bad.tif").write_bytes(b"nothing")
    with pytest.raises(TerrainError, match="cannot be read"):
        read_elevation(tmp_path / "bad.tif")


def test_copernicus_window_is_cut_joined_and_kept(tmp_path, monkeypatch):
    """Two one-degree tiles meet at 77 east. The window has to be joined and used again offline."""
    opened = []

    def tile(name):
        path = tmp_path / f"{name}.tif"
        if not path.exists():
            east = float(name.split("_E")[1][:3])
            grid = from_origin(east, 29, 1 / 360, 1 / 360)
            with rasterio.open(path, "w", driver="GTiff", count=1, height=360, width=360,
                               dtype="float32", crs="EPSG:4326", transform=grid) as file:
                file.write(np.full((1, 360, 360), east, np.float32))
        opened.append(name)
        return str(path)

    monkeypatch.setattr(terrain, "copernicus_address", tile)
    here = Photo(np.zeros((500, 500, 3), np.uint8), np.ones((500, 500), bool), (1, 1),
                 rasterio.CRS.from_epsg(4326), from_origin(76.997, 28.5, 1e-5, 1e-5))
    found = terrain.fetch_copernicus(here, tmp_path / "cache")
    assert len(opened) == 2 and set(np.unique(found.heights)) == {76, 77}
    opened.clear()
    again = terrain.fetch_copernicus(here, tmp_path / "cache")
    assert opened == [] and np.array_equal(again.heights, found.heights)


def test_no_network_says_what_to_do_instead(tmp_path, monkeypatch):
    monkeypatch.setattr(terrain, "copernicus_address",
                        lambda name: "/vsicurl/http://127.0.0.1:9/none.tif")
    with pytest.raises(TerrainError, match="--dem"):
        terrain.fetch_copernicus(photo(), tmp_path)


def test_a_network_that_never_answers_is_given_up_soon(tmp_path, monkeypatch):
    """Venue Wi-Fi that connects but leads nowhere. The photo lies on four elevation tiles."""
    with socket.create_server(("127.0.0.1", 0)) as silent:
        port = silent.getsockname()[1]
        monkeypatch.setattr(terrain, "copernicus_address",
                            lambda name: f"/vsicurl/http://127.0.0.1:{port}/{name}.tif")
        monkeypatch.setattr(terrain, "PATIENCE", 1)
        here = Photo(np.zeros((60, 60, 3), np.uint8), np.ones((60, 60), bool), (1, 1),
                     rasterio.CRS.from_epsg(4326), from_origin(77.9999, 13.0001, 1e-5, 1e-5))
        began = time.time()
        with pytest.raises(TerrainError, match="could not be reached"):
            terrain.fetch_copernicus(here, tmp_path / "cache")
        assert time.time() - began < 6
