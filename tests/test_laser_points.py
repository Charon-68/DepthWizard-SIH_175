import json

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform

from src.datum import shift
from src.laser_points import pieces, read_beams, sample
from src.photo import Photo

UTM = CRS.from_epsg(32643)
EAST, NORTH = 640_000, 1_100_000  # Kochi


@pytest.fixture
def photo():
    return Photo(np.zeros((400, 200, 3), np.uint8), np.ones((400, 200), bool), (0.5, 0.5), UTM,
                 from_origin(EAST, NORTH, 0.5, 0.5))


def points(metres, heights, x=50.25):
    """Points so many metres south of the edge of the photo, `heights` above EGM2008."""
    y = NORTH - 0.25 - np.asarray(metres, float)
    lon, lat = map(np.array, transform(UTM, "EPSG:4326", np.full(len(y), EAST + x), y))
    up = np.asarray(heights) + shift("egm2008", "wgs84", lon, lat)
    return np.stack([lat, lon, up], 1).tolist()


def file(path, heights, x=50.25, confidence="High", beam="gt1l", noise=((0, 900),)):
    """Laser points every half metre from north to south, and `noise` as (metres, height)."""
    data = points(0.5 * np.arange(len(heights)), heights, x)
    noise = points(*zip(*noise, strict=True), x)
    path.write_text(json.dumps([{"beam_name": beam, "series": [
        {"name": "Noise", "photon_count": len(noise), "data": noise},
        {"name": confidence, "photon_count": len(data), "data": data},
        {"name": "Low", "photon_count": 0, "data": []}]}]))
    return path


def test_heights_count_from_the_same_zero_and_lie_at_their_pixels(tmp_path, photo):
    found = pieces(read_beams(file(tmp_path / "a.json", np.full(400, 7.0))), photo)
    assert len(found) == 20  # 200 m in pieces of 10 m
    assert found[0].height == pytest.approx(7, abs=0.01)  # and the noise at 900 m is left out
    assert set(found[0].columns) == {100} and set(found[0].rows) == set(range(20))


def test_a_roof_is_told_from_the_ground_by_the_laser_alone(tmp_path, photo):
    heights = np.full(400, 7.0)
    heights[100:140] = 15  # a roof, 20 m long
    found = pieces(read_beams(file(tmp_path / "a.json", heights)), photo)
    assert [i for i, piece in enumerate(found) if piece.raised] == [5, 6]
    assert found[5].height == pytest.approx(15, abs=0.01)


def test_pieces_with_mixed_heights_or_few_points_are_left_out(tmp_path, photo):
    heights = np.full(400, 7.0)
    heights[100:120:2] = 12  # crown and ground in the same 10 m
    assert len(pieces(read_beams(file(tmp_path / "a.json", heights)), photo)) == 19
    weak = file(tmp_path / "b.json", heights, confidence="Low")
    assert pieces(read_beams(weak), photo) == []


def test_ground_seen_between_the_crowns_of_trees_is_left_out(tmp_path, photo):
    """The surface there is the crowns, but most points come from the ground below them."""
    crowns = [(metres, 16.0) for metres in range(102, 128, 5)]
    found = pieces(read_beams(file(tmp_path / "a.json", np.full(400, 7.0), noise=crowns)), photo)
    assert {int(piece.rows[0]) // 20 for piece in found} == {*range(20)} - {9, 10, 11, 12, 13}


def test_even_noise_by_day_does_not_look_like_trees(tmp_path, photo):
    rng = np.random.default_rng(0)
    noise = np.stack([rng.uniform(0, 200, 2000), rng.uniform(-300, 700, 2000)], 1)
    beams = read_beams(file(tmp_path / "a.json", np.full(400, 7.0), noise=noise))
    assert len(pieces(beams, photo)) >= 15
    crowns = [(metres, 16 + metres % 3) for metres in np.arange(100, 130, 1.5)]
    beams = read_beams(file(tmp_path / "b.json", np.full(400, 7.0), noise=[*noise, *crowns]))
    assert not {10, 11, 12} & {int(piece.rows[0]) // 20 for piece in pieces(beams, photo)}


def test_points_outside_the_photo_or_on_its_empty_part_do_not_count(tmp_path, photo):
    photo.valid[:200] = False
    assert len(pieces(read_beams(file(tmp_path / "a.json", np.full(500, 7.0))), photo)) == 10
    assert pieces(read_beams(file(tmp_path / "b.json", np.full(400, 7.0), x=150.25)), photo) == []


def test_a_surface_is_read_at_the_points(tmp_path, photo):
    found = pieces(read_beams(file(tmp_path / "a.json", np.full(400, 7.0))), photo)
    surface = np.repeat(np.arange(400.0)[:, None], 200, 1)
    assert sample(surface, found)[:2] == pytest.approx([9.5, 29.5])
    surface[0:20] = np.nan
    assert np.isnan(sample(surface, found)[0])
