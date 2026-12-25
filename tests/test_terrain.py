import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


@pytest.mark.parametrize("cell", [1, 2, 5, 10, 20, 30, 90])
def test_detail_never_counts_a_building_twice(cell):
    """A fine elevation model already has the houses. Perfect detail must not add them again."""
    rows, cols = np.mgrid[0:1080, 0:1080]
    houses = np.zeros((1080, 1080))
    for r in range(30, 1040, 60):
        for c in range(20, 1040, 50):
            houses[r:r + 20, c:c + 15] = 10
    surface = 200 + 0.05 * cols + houses
    coarse = surface.reshape(1080 // cell, cell, 1080 // cell, cell).mean((1, 3))
    utm, corner = rasterio.CRS.from_epsg(32643), from_origin(500_000, 2_000_000, 1, 1)
    model = Elevation(coarse.astype(np.float32), utm, corner @ rasterio.Affine.scale(cell), "dem")
    inner = np.s_[390:690, 390:690]
    here = Photo(np.zeros((300, 300, 3), np.uint8), np.ones((300, 300), bool), (1, 1), utm,
                 corner @ rasterio.Affine.translation(390, 390))
    alone = absolute_heights(here, np.zeros((300, 300), np.float32), model)
    ours = absolute_heights(here, houses[inner].astype(np.float32), model)
    assert rmse(ours, surface[inner]) <= rmse(alone, surface[inner]) + 0.01
    if cell >= 10:
        assert rmse(ours, surface[inner]) < 0.8 * rmse(alone, surface[inner])


def test_points_in_a_line_or_a_cluster_only_move_the_surface():
    """They say nothing about the slope across the line. A tilt from them would be made of noise."""
    flat, noise = np.full((400, 400), 60, np.float32), np.random.default_rng(1)
    here = Photo(np.zeros((400, 400, 3), np.uint8), np.ones((400, 400), bool), (1, 1),
                 rasterio.CRS.from_epsg(32643), from_origin(500_000, 2_000_000, 1, 1))
    for east, north in (((5, 395), (3, 6)), ((190, 210), (190, 210))):  # a road, a yard
        points = [(500_000 + noise.uniform(*east), 2_000_000 - noise.uniform(*north),
                   noise.normal(0, 0.5)) for _ in range(10)]
        moved, note = adjust_to_points(here, flat, points)
        assert np.ptp(moved) == 0 and abs(moved.mean()) < 1
        assert "line" in note
    spread = [(500_000 + x, 2_000_000 - y, 0.02 * x) for x in (20, 200, 380) for y in (20, 380)]
    tilted, note = adjust_to_points(here, flat, spread)
    assert abs(tilted[200, 390] - 0.02 * 390) < 0.2 and "line" not in note


@pytest.fixture
def two_tiles(tmp_path, monkeypatch):
    """Two one-degree tiles that meet at 77 east, on a server that can fail."""
    answers = {}

    def tile(name):
        east = int(name.split("_E")[1][:3])
        if answers.get(east, 200) != 200:
            return f"/vsicurl/{answers['server']}/{answers[east]}/{name}.tif"
        path = tmp_path / f"{name}.tif"
        with rasterio.open(path, "w", driver="GTiff", count=1, height=360, width=360,
                           dtype="float32", crs="EPSG:4326",
                           transform=from_origin(east, 29, 1 / 360, 1 / 360)) as file:
            file.write(np.full((1, 360, 360), 50, np.float32))
        return str(path)

    class Failing(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_error(int(self.path.split("/")[1]))
        do_HEAD = do_GET

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Failing)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    answers["server"] = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setattr(terrain, "copernicus_address", tile)
    yield answers
    server.shutdown()
    server.server_close()


BORDER = Photo(np.zeros((500, 500, 3), np.uint8), np.ones((500, 500), bool), (1, 1),
               rasterio.CRS.from_epsg(4326), from_origin(76.997, 28.5, 1e-5, 1e-5))


def test_a_tile_that_fails_is_not_replaced_by_invented_ground(tmp_path, two_tiles):
    two_tiles[76] = 503
    with pytest.raises(TerrainError, match="try again"):
        terrain.fetch_copernicus(BORDER, tmp_path / "cache")
    del two_tiles[76]  # the server is well again, and nothing wrong was kept
    assert set(np.unique(terrain.fetch_copernicus(BORDER, tmp_path / "cache").heights)) == {50}


def test_open_sea_has_no_tile_and_is_level_zero(tmp_path, two_tiles):
    two_tiles[76] = 404
    found = terrain.fetch_copernicus(BORDER, tmp_path / "cache")
    assert set(np.unique(found.heights)) == {0, 50}
    two_tiles[77] = 404
    with pytest.raises(TerrainError, match="no elevation"):
        terrain.fetch_copernicus(BORDER, tmp_path / "other")


def test_holes_of_a_reference_stay_holes(tmp_path):
    heights = np.full((100, 100), 7, np.float32)
    heights[40:46, 40:46] = np.nan
    here = Photo(np.zeros((100, 100, 3), np.uint8), np.ones((100, 100), bool), (1, 1),
                 rasterio.CRS.from_epsg(32643), from_origin(500_000, 2_000_000, 1, 1))
    laser = Elevation(heights, here.crs, here.transform, "laser")
    assert np.isnan(terrain.on_photo_grid(laser, here, fill=False)[41:45, 41:45]).all()
    assert np.isfinite(terrain.on_photo_grid(laser, here)).all()
    laser.heights[np.isfinite(heights)] = 0  # by the sea, where the ground is level zero
    assert (terrain.on_photo_grid(laser, here) == 0).all()


def test_scale_offset_and_feet_are_applied(tmp_path):
    path = tmp_path / "a.tif"
    with rasterio.open(path, "w", driver="GTiff", count=1, height=20, width=20, dtype="int16",
                       crs="EPSG:32643", transform=PLACE) as file:
        file.write(np.full((1, 20, 20), 3000, np.int16))
        file.scales, file.offsets = (0.1,), (5,)
    assert np.allclose(read_elevation(path).heights, 305)
    with rasterio.open(path, "r+") as file:
        file.units = ("ft",)
    assert np.allclose(read_elevation(path).heights, 305 * 0.3048)


def test_points_without_numbers_are_refused(tmp_path):
    (tmp_path / "p.csv").write_text("x,y,height\n500010,1999990,nan\n")
    with pytest.raises(TerrainError, match="one number in each"):
        read_points(tmp_path / "p.csv", photo())
