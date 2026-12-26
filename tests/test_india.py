"""The Indian test scenes, offline: fetching, measuring the shift, and scoring once."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from scripts import evaluate_india, fetch_india
from scripts.fetch_scenes import grid_bounds, read_part, scene_grid
from src.datum import shift
from src.photo import Photo, read_photo
from src.scores import TileScores
from src.terrain import Elevation, read_elevation
from tests.test_evaluate import model_file
from tests.test_evaluate_scenes import write_layer
from tests.test_photo import picture, write_tiff

ALONE = "elevation model alone"
HOUSE = 0.1  # share of the scene


# ---------------------------------------------------------------- scoring


@pytest.fixture
def scenes(tmp_path):
    """Two flat places at 100 m with one house of 12 m, measured above the ellipsoid."""
    level = float(shift("egm2008", "wgs84", 75.0, 18.09))
    assert abs(level) > 50  # so that a forgotten conversion cannot pass
    for name in ("in_urban_a", "in_hilly_b"):
        folder = tmp_path / "scenes" / name
        folder.mkdir(parents=True)
        write_tiff(folder / "photo.tif", picture(240, 240).transpose(2, 0, 1),
                   transform=from_origin(500_000, 2_000_000, 0.5, 0.5))
        surface = np.full((60, 60), 100 + level)
        surface[20:38, 20:40] += 12  # a tenth of the cells
        write_layer(folder / "dsm.tif", surface, 2)
        write_layer(folder / "dem.tif", np.full((12, 12), 102.0), 30, 499_880, 2_000_120)
        write_layer(folder / "srtm.tif", np.full((12, 12), 105.0), 30, 499_880, 2_000_120)
        (folder / "scene.json").write_text(json.dumps({
            "request": {"name": name, "landscape": name.split("_")[1], "split": "test"},
            "quality": {"alignment": {"dsm_east_of_photo_m": 20.0, "dsm_north_of_photo_m": -4.0}}}))
    return tmp_path / "scenes"


def run(scenes, tmp_path):
    model = model_file(tmp_path / "flat.safetensors", -9)  # says about 0 m everywhere
    evaluate_india.main([model, "--scenes", str(scenes), "--device", "cpu",
                         "--out", str(tmp_path / "india.json")])
    return json.loads((tmp_path / "india.json").read_text("utf-8"))


def test_heights_are_compared_on_the_cells_and_zero_level_of_the_reference(scenes, tmp_path):
    saved = run(scenes, tmp_path)
    assert saved["scenes"] == ["in_hilly_b", "in_urban_a"]
    for name in (ALONE, "flat"):
        scores = TileScores.from_json(saved["scores"]["against stereo"][name])
        for place in (None, "in urban a", "in hilly b"):
            found = scores.summary(place)["all"]
            assert found["pixels"] == 60 * 60 * (1 if place else 2)
            assert found["bias"] == pytest.approx(2 - 12 * HOUSE, abs=0.05)
            # all but the steady difference: the house that nobody saw
            assert evaluate_india.without_bias(found) == pytest.approx(12 * (HOUSE * 0.9) ** 0.5,
                                                                       abs=0.05)
    srtm = TileScores.from_json(saved["scores"]["against SRTM"][ALONE]).summary()["all"]
    truth = 105 + float(shift("egm96", "egm2008", 75.0, 18.09))
    assert srtm["bias"] == pytest.approx(102 - truth, abs=0.05)


def test_the_moved_photo_is_a_question_of_its_own(scenes, tmp_path):
    saved = run(scenes, tmp_path)["scores"]
    still, moved = (TileScores.from_json(saved[q]["flat"]).summary("in urban a")["all"]["pixels"]
                    for q in ("against stereo", "against stereo, photo moved"))
    # 20 m east and 4 m south: ten columns and two rows of 2 m cells lose their photo
    assert still == 60 * 60 and moved == 50 * 58


def test_scores_are_made_once_and_can_be_shown_again(scenes, tmp_path, capsys):
    run(scenes, tmp_path)
    first = capsys.readouterr().out
    before = (tmp_path / "india.json").read_bytes()
    with pytest.raises(SystemExit, match="scored once"):
        run(scenes, tmp_path)
    assert (tmp_path / "india.json").read_bytes() == before
    evaluate_india.main(["--show", str(tmp_path / "india.json")])
    again = capsys.readouterr().out
    assert again.strip() in first and "not laser" in again
    assert "in urban a" in again and "RMSE without bias" in again
    with pytest.raises(SystemExit, match="nothing has been scored"):
        evaluate_india.main(["--show", str(tmp_path / "other.json")])


def test_missing_scenes_are_explained(tmp_path):
    with pytest.raises(SystemExit, match="fetch_india"):
        run(tmp_path / "nothing", tmp_path)


# ---------------------------------------------------------------- the shift between the two


def bumpy(cells=501, seed=0):
    """A slope with hills, houses and terraces of many sizes."""
    rng, surface = np.random.default_rng(seed), np.zeros((cells, cells))
    for size, height in ((60, 60), (20, 15), (5, 4)):
        coarse = rng.normal(0, height, (cells // size + 3,) * 2)
        at = np.arange(cells) / size
        low, part = at.astype(int), (at % 1)[:, None]
        rows = coarse[low] * (1 - part) + coarse[low + 1] * part
        surface += rows[:, low] * (1 - part.T) + rows[:, low + 1] * part.T
    return (surface + np.arange(cells) * 0.5).astype(np.float32)


def test_a_known_shift_is_found_with_the_right_sign():
    surface = bumpy()
    west, north = 362_000 - 0.011, 3_381_000 + 0.58  # the grid of the real surface is odd as well
    stereo = Elevation(surface, rasterio.crs.CRS.from_epsg(32644), from_origin(west, north, 2, 2),
                       "toy", zero="wgs84")
    # The photo shows everything 6 m too far west and 4 m too far north.
    lit = np.kron(fetch_india.shading(surface), np.ones((4, 4)))
    photo = np.repeat((lit[None] * 200 + 20).astype(np.uint8), 3, 0)
    grid = from_origin(west - 6, north + 4, 0.5, 0.5), *photo.shape[1:]
    found = fetch_india.measure_shift(photo, grid, stereo)
    assert found["dsm_east_of_photo_m"] == pytest.approx(6, abs=0.3)
    assert found["dsm_north_of_photo_m"] == pytest.approx(-4, abs=0.3)
    assert found["correlation"] > 0.9 and found["clear_patches"] == "16 of 16"
    # Moving the photo by that much puts it onto the surface.
    scene = {"quality": {"alignment": {"dsm_east_of_photo_m": 6, "dsm_north_of_photo_m": -4}}}
    shown = Photo(photo.transpose(1, 2, 0), np.ones(photo.shape[1:], bool), (0.5, 0.5),
                  stereo.crs, grid[0])
    corner = evaluate_india.moved(shown, scene).transform
    assert (corner.c, corner.f) == pytest.approx((west, north))


def test_the_one_of_three_that_is_wrong_is_named():
    def layer(heights, pixel):
        return Elevation(heights.astype(np.float32), rasterio.crs.CRS.from_epsg(32644),
                         from_origin(362_000, 3_381_000, pixel, pixel), "toy", zero="egm2008")

    ground = np.arange(400.0).reshape(20, 20)
    wrong = ground + 3
    wrong[:10, :4] -= 40  # a tenth of the cells
    stereo = layer(np.kron(ground, np.ones((15, 15))), 2)
    found = fetch_india.who_stands_alone(stereo, layer(wrong, 30), layer(ground - 5, 30))
    assert found == {"stereo": 0, "copernicus": 0.1, "srtm": 0}
    against = fetch_india.against_model(stereo, layer(wrong, 30))
    assert against["dsm_minus_model_median_m"] == -3
    assert against["share_over_10m_from_median"] == 0.1


# ---------------------------------------------------------------- fetching


SCENE = {"name": "in_toy", "source": "in", "landscape": "hilly", "split": "test",
         "region": "Chamoli", "x": 362_100, "y": 3_381_350, "size_m": 1000, "pixel_m": 0.5}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The remote files served from disk: a photo in degrees and a surface with an odd corner."""
    files, grid = {}, scene_grid(SCENE)
    west, south, east, north = transform_bounds("EPSG:32644", "EPSG:4326", *grid_bounds(grid))
    step = 3.4764801495425233e-06 * 4  # four times coarser than the real one, to be quick
    shape = (3, int((north - south) / step) + 40, int((east - west) / step) + 40)
    files["photo"] = tmp_path / "photo_in_degrees.tif"
    write_tiff(files["photo"], np.random.default_rng(0).integers(60, 200, shape, np.uint8),
               crs="EPSG:4326", transform=from_origin(west - 20 * step, north + 20 * step, step,
                                                      step))
    corner = 361_399.9889369956, 3_382_050.5802723276
    surface = bumpy(701) + 1700
    for kind, values in {"wmean": surface, "count": np.full(surface.shape, 3.0),
                         "nmad": np.full(surface.shape, 0.5)}.items():
        files[kind] = tmp_path / f"{kind}.tif"
        with rasterio.open(files[kind], "w", driver="GTiff", height=701, width=701, count=1,
                           dtype="float32", crs="EPSG:32644", nodata=-9999,
                           transform=from_origin(*corner, 2, 2)) as file:
            file.write(values.astype(np.float32), 1)

    def local(path, *rest):
        kind = "photo" if "oin-hotosm" in path else path.split("PHR_")[1].split(".tif")[0]
        return read_part(files[kind], *rest)

    cells = from_origin(west - 0.0015, north + 0.0015, 1 / 3600, 1 / 3600)
    model = np.full((1, 50, 55), 1700, np.float32) + np.arange(55, dtype=np.float32) / 10
    monkeypatch.setattr(fetch_india, "read_part", local)
    for name in ("fetch_dem", "fetch_srtm"):
        monkeypatch.setattr(fetch_india, name, lambda *_: (model, (cells, 50, 55), ["a url"]))
    return files


def test_a_scene_keeps_the_cells_of_the_surface_and_says_where_it_comes_from(world, tmp_path):
    out = tmp_path / "out"
    assert "MB" in fetch_india.fetch_scene(SCENE, out)
    folder = out / "in_toy"
    with rasterio.open(folder / "dsm.tif") as mine, rasterio.open(world["wmean"]) as source:
        assert mine.res == (2, 2) and mine.crs == source.crs
        window = rasterio.windows.from_bounds(*mine.bounds, source.transform).round()
        np.testing.assert_array_equal(mine.read(1), source.read(1, window=window))
        west, south, east, north = grid_bounds(scene_grid(SCENE))
        assert mine.bounds.left <= west and mine.bounds.right >= east
        assert mine.bounds.bottom <= south and mine.bounds.top >= north
    photo = read_photo(folder / "photo.tif")
    assert photo.rgb.shape == (2000, 2000, 3) and photo.pixel == pytest.approx((0.5, 0.5), rel=0.01)
    about = json.loads((folder / "scene.json").read_text("utf-8"))
    assert about["request"] == SCENE and about["request"]["split"] == "test"
    assert all("BY-NC" in about["licence"][name] for name in ("photo", "dsm"))
    level = about["height_system"]["egm2008_minus_dsm_m"]
    assert level == pytest.approx(float(shift("wgs84", "egm2008", *about["lon_lat"])), abs=0.02)
    assert about["quality"]["surface"]["spread_between_pairs_median_m"] == 0.5
    # The toy models say 1700 m above sea level and the surface about 1825 m above the ellipsoid.
    mean = float(read_elevation(folder / "dsm.tif").heights.mean())
    found = about["quality"]["against_copernicus"]
    assert found["cells"] > 800
    assert found["dsm_minus_model_mean_m"] == pytest.approx(mean + level - 1700, abs=3)
    assert set(about["sha256_of_pixels"]) == {"photo", "dsm", "dem", "srtm"}


def test_a_finished_scene_is_kept_and_a_failed_one_leaves_nothing(world, tmp_path, monkeypatch):
    out = tmp_path / "out"
    fetch_india.fetch_scene(SCENE, out)
    assert fetch_india.fetch_scene(SCENE, out) == "already there"
    monkeypatch.setattr(fetch_india, "write_tif",
                        lambda *_: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        fetch_india.fetch_scene(SCENE | {"name": "in_other"}, out)
    assert not (out / "in_other").exists()


def test_places_outside_the_photo_or_the_surface_are_refused(world, tmp_path):
    with pytest.raises(ValueError, match="blank"):
        fetch_india.fetch_scene(SCENE | {"x": 362_700}, tmp_path / "out")


def test_the_list_holds_a_few_separate_test_scenes():
    scenes = json.loads(fetch_india.LIST.read_text("utf-8"))
    assert 3 <= len(scenes) <= 6 and len({s["name"] for s in scenes}) == len(scenes)
    assert {s["split"] for s in scenes} == {"test"}
    assert {s["landscape"] for s in scenes} == {"urban", "sparse", "forest", "hilly"}
    for i, a in enumerate(scenes):
        assert a["size_m"] == 1000 and a["pixel_m"] == 0.5 and "_" in a["name"]
        for b in scenes[i + 1:]:
            assert max(abs(a["x"] - b["x"]), abs(a["y"] - b["y"])) >= 1000, (a["name"], b["name"])
