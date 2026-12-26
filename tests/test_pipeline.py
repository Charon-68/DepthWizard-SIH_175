import json

import numpy as np
import pytest
import rasterio
import rasterio.warp
import torch
from affine import Affine
from PIL import Image

from src import pipeline
from src.height_model import HeightModel
from src.photo import read_photo
from src.pipeline import Result, estimate, save, view
from src.terrain import Elevation, TerrainError, on_photo_grid, read_elevation
from tests.test_glb import read as glb
from tests.test_photo import picture, write_tiff


class Bright(torch.nn.Module):
    """A stand-in network: bright red means 20 m tall."""

    multiple = 14

    def __init__(self):
        super().__init__()
        self.anything = torch.nn.Parameter(torch.zeros(1))

    def forward(self, image):
        return image[:, :1] * 20


@pytest.fixture
def model():
    return HeightModel(Bright(), pixel=0.5, name="bright")


@pytest.fixture
def geotiff(tmp_path):
    return write_tiff(tmp_path / "photo.tif", picture(200, 240).transpose(2, 0, 1))


@pytest.fixture
def flat():
    """An elevation model that says 300 m everywhere around the test photo."""
    return Elevation(np.full((40, 40), 300, np.float32), rasterio.CRS.from_epsg(32643),
                     rasterio.transform.from_origin(499_500, 2_000_500, 30, 30), "flat", "sea")


def test_a_plain_picture_gives_relative_heights(tmp_path, model):
    Image.fromarray(picture(200, 240)).save(tmp_path / "a.png")
    result = estimate(read_photo(tmp_path / "a.png"), model)
    assert result.kind == "relative" and result.surface is None
    assert result.above_ground.shape == (200, 240)
    assert any("scale" in note for note in result.notes)


def test_a_known_scale_gives_metres_above_ground(tmp_path, model):
    Image.fromarray(picture(200, 240)).save(tmp_path / "a.png")
    result = estimate(read_photo(tmp_path / "a.png", 0.6), model)
    assert result.kind == "above ground"
    assert result.above_ground[100, 230] > 15 > 4 > result.above_ground[100, 10]


def test_a_geotiff_gives_absolute_heights_with_the_same_coordinates(tmp_path, model, geotiff, flat):
    result = estimate(read_photo(geotiff), model, elevation=flat)
    assert result.kind == "absolute"
    assert abs(np.nanmean(result.surface) - 300) < 1
    files = save(result, tmp_path / "out")
    with rasterio.open(files["surface"]) as made, rasterio.open(geotiff) as given:
        assert made.crs == given.crs and made.transform == given.transform
        assert made.shape == given.shape
        assert np.allclose(made.read(1), result.surface)
    about = json.loads(files["about"].read_text("utf-8"))
    assert about["kind"] == "absolute" and about["metres_per_pixel"][0] == pytest.approx(0.6, 0.01)


def test_reference_heights_are_compared_on_the_grid_of_the_photo(tmp_path, model, geotiff, flat):
    photo = read_photo(geotiff)
    truth = estimate(photo, model, elevation=flat).surface + 2
    reference = Elevation(truth, photo.crs, photo.transform, "lidar.tif")
    result = estimate(photo, model, elevation=flat, reference=reference)
    assert result.scores["bias"] == pytest.approx(-2, abs=0.05)
    assert result.scores["RMSE"] == pytest.approx(2, abs=0.05)
    assert result.scores["correlation"] > 0.99
    alone = result.baseline
    assert alone["RMSE"] > result.scores["RMSE"]  # what the elevation model scores by itself


def test_a_reference_that_covers_nothing_is_refused(model, geotiff, flat):
    away = Elevation(np.ones((9, 9), np.float32), rasterio.CRS.from_epsg(32643),
                     rasterio.transform.from_origin(0, 0, 30, 30), "far.tif")
    with pytest.raises(TerrainError, match="does not cover"):
        estimate(read_photo(geotiff), model, elevation=flat, reference=away)


def test_empty_parts_of_the_photo_stay_empty(tmp_path, model, flat):
    bands = picture(200, 240).transpose(2, 0, 1).copy()
    bands[:, :, :60] = 0
    path = write_tiff(tmp_path / "a.tif", bands, nodata=0)
    result = estimate(read_photo(path), model, elevation=flat)
    assert np.isnan(result.surface[:, :58]).all() and np.isfinite(result.surface[8:, 62:]).all()


def coarse_photo(folder, pixel, shape=(60, 80)):
    place = rasterio.transform.from_origin(499_600, 2_000_400, pixel, pixel)
    return read_photo(write_tiff(folder / "a.tif", picture(*shape).transpose(2, 0, 1),
                                 transform=place))


@pytest.mark.parametrize("pixel", [5, 10])
def test_the_photo_counts_down_to_pixels_of_ten_metres(tmp_path, model, flat, pixel):
    result = estimate(coarse_photo(tmp_path, pixel), model, elevation=flat)
    assert result.estimated and np.nanmax(result.above_ground) > 0
    assert not np.allclose(result.surface, 300, atol=0.01)


def test_even_coarser_pixels_use_the_elevation_model_alone(tmp_path, model, flat):
    result = estimate(coarse_photo(tmp_path, 10.5), model, elevation=flat)
    assert result.kind == "absolute" and np.allclose(result.surface, 300, atol=0.01)
    assert not result.estimated and any("10 m" in note for note in result.notes)


def test_a_coarse_photo_of_a_whole_region_would_take_hours(tmp_path, model, flat, monkeypatch):
    """The network enlarges every photo to its own pixels, so the area sets the time."""
    monkeypatch.setattr(pipeline, "LARGEST_REGION", 0.45)
    photo = coarse_photo(tmp_path, 10)  # 0.48 square kilometres
    result = estimate(photo, model, elevation=flat)
    assert np.allclose(result.surface, 300, atol=0.01) and not result.estimated
    assert any("smaller part" in note for note in result.notes)
    monkeypatch.setattr(pipeline, "LARGEST_REGION", 0.5)
    assert estimate(photo, model, elevation=flat).estimated


def test_a_coarse_reference_is_compared_on_its_own_large_cells(model, geotiff, flat):
    """One 30 m cell holds the average of roofs and streets, so ours is averaged as well."""
    result = estimate(read_photo(geotiff), model, elevation=flat, reference=flat)
    assert result.scores["RMSE"] < 2  # the fine detail averages out inside a cell
    assert result.scores["pixels"] < 40
    assert any("30 m" in note for note in result.notes)


def test_a_fine_reference_is_not_blurred(model, geotiff, flat):
    photo = read_photo(geotiff)
    steps = np.where(np.arange(240) % 20 < 10, 300, 310).astype(np.float32)
    truth = np.broadcast_to(steps, (200, 240)).copy()
    reference = Elevation(truth, photo.crs, photo.transform, "lidar.tif")
    result = estimate(photo, model, elevation=flat, reference=reference)
    assert np.allclose(result.reference, truth, atol=1e-3)


def test_empty_parts_do_not_disturb_the_rest(tmp_path, model):
    """The network must not see a black or white border as a building."""
    seen = []
    model.network.register_forward_pre_hook(lambda _, given: seen.append(given[0].clone()))
    rgba = np.dstack([picture(100, 120), np.full((100, 120), 255, np.uint8)])
    rgba[:, :50] = (255, 255, 255, 0)
    Image.fromarray(rgba).save(tmp_path / "a.png")
    estimate(read_photo(tmp_path / "a.png", 0.5), model)
    real = rgba[:, 50:, :3].reshape(-1, 3).mean(0) / 255
    assert np.allclose(seen[0][0, :, 50, 10], real, atol=0.02)


def test_another_zero_level_is_noticed_and_also_scored_without_it(geotiff, model, flat):
    """India's CartoDEM counts from another zero level than Copernicus, up to 100 m away."""
    shifted = Elevation(flat.heights + 60, flat.crs, flat.transform, "cartodem.tif", "ellipsoid")
    result = estimate(read_photo(geotiff), model, flat, reference=shifted)
    assert result.scores["bias"] == pytest.approx(-60, abs=11)
    assert any("looks like another zero level" in note for note in result.notes)
    assert result.scores["RMSE without bias"] < 12 < 40 < result.scores["RMSE"]
    close = Elevation(flat.heights + 3, flat.crs, flat.transform, "lidar.tif", "sea")
    assert not any("looks like" in note
                   for note in estimate(read_photo(geotiff), model, flat, reference=close).notes)


def test_relative_heights_never_claim_metres(tmp_path, model):
    """ISRO: a picture without coordinates has no metric scale. The file must not suggest one."""
    Image.fromarray(picture(60, 70)).save(tmp_path / "a.png")
    files = save(estimate(read_photo(tmp_path / "a.png"), model), tmp_path / "out")
    assert files["relative"].name == "relative_height.tif" and "above_ground" not in files
    with rasterio.open(files["relative"]) as file:
        assert file.units == (None,) and file.descriptions == ("relative height, no unit",)
        assert "metre" not in json.dumps(file.tags())
    known = save(estimate(read_photo(tmp_path / "a.png", 0.5), model), tmp_path / "known")
    with rasterio.open(known["above_ground"]) as file:
        assert file.units == ("metre",)


def utm(photo, rows, columns):
    """Where pixel centres lie in metres, whatever the photo's own coordinates are."""
    xs, ys = photo.transform @ (np.asarray(columns) + 0.5, np.asarray(rows) + 0.5)
    return rasterio.warp.transform(photo.crs, "EPSG:32643", np.ravel(xs), np.ravel(ys))


@pytest.mark.parametrize(("crs", "turn", "flip"), [
    ("EPSG:32643", 30, 1), ("EPSG:32643", -100, 1), ("EPSG:32643", 0, -1),  # turned, south up
    ("EPSG:3857", 0, 1), ("EPSG:7755", 12, 1), ("EPSG:4326", 0, 1)])  # web map, India LCC, degrees
def test_every_pixel_gets_the_height_of_its_own_place(tmp_path, model, crs, turn, flip):
    """An elevation model that rises 1 m per 10 m to the east, under photos in odd grids."""
    x, y = np.ravel(rasterio.warp.transform("EPSG:32643", crs, [500_000], [2_000_000]))
    side = 0.6 / 111_000 if crs == "EPSG:4326" else 0.6
    grid = (Affine.translation(x, y) @ Affine.rotation(turn) @ Affine.scale(side, -side * flip))
    path = write_tiff(tmp_path / "a.tif", np.full((3, 160, 200), 0, np.uint8), crs=crs,
                      transform=grid)
    columns = np.arange(200)
    slope = Elevation(np.tile((30 * columns + 15) * 0.1, (200, 1)).astype(np.float32),
                      rasterio.CRS.from_epsg(32643),
                      rasterio.transform.from_origin(497_000, 2_003_000, 30, 30), "slope", "sea")
    photo = read_photo(path)
    result = estimate(photo, model, elevation=slope)
    rows, columns = np.mgrid[5:155:30, 5:195:30]
    east, _ = utm(photo, rows, columns)
    expected = (np.array(east) - 497_000) * 0.1
    assert np.allclose(result.surface[rows, columns].ravel(), expected, atol=0.1)
    with rasterio.open(save(result, tmp_path / "out")["surface"]) as made:
        assert made.transform.almost_equals(grid, precision=1e-9) and made.crs == photo.crs


def test_both_versions_of_the_surface_are_saved_under_clear_names(tmp_path, model, geotiff, flat):
    """Laser heights show buildings, SRTM does not. Nobody should have to know that beforehand."""
    result = estimate(read_photo(geotiff), model, elevation=flat, reference=flat)
    files = save(result, tmp_path / "out")
    assert files["surface"].name == "surface_with_buildings_and_trees.tif"
    assert files["large_shapes"].name == "surface_large_shapes_only.tif"
    with rasterio.open(files["surface"]) as full, rasterio.open(files["large_shapes"]) as plain:
        assert np.ptp(full.read(1)) > 5 and np.ptp(plain.read(1)) < 0.01
        assert plain.crs == full.crs and plain.transform == full.transform
        assert plain.tags()["heights"] == full.tags()["heights"]
    scores = json.loads(files["about"].read_text("utf-8"))["scores_against_reference"]
    assert scores["surface_with_buildings_and_trees.tif"] == result.scores
    assert scores["surface_large_shapes_only.tif"] == result.baseline


def test_measured_points_move_both_versions(tmp_path, model, geotiff, flat):
    photo = read_photo(geotiff)
    x, y = photo.transform @ (20, 20)
    result = estimate(photo, model, elevation=flat, points=[(x, y, 350.0)])
    with rasterio.open(save(result, tmp_path / "out")["large_shapes"]) as plain:
        assert plain.read(1)[20, 20] == pytest.approx(350, abs=0.1)


def test_a_coarse_reference_that_prefers_the_plain_model_says_so(model, geotiff, flat):
    result = estimate(read_photo(geotiff), model, elevation=flat, reference=flat)
    assert result.scores["RMSE"] > result.baseline["RMSE"]
    assert any("coarse" in note and "detail" in note for note in result.notes)


def test_a_reference_with_cells_larger_than_the_photo_says_so(tmp_path, model, flat):
    path = write_tiff(tmp_path / "a.tif", picture(40, 40).transpose(2, 0, 1),
                      transform=rasterio.transform.from_origin(500_005, 1_999_995, 0.5, 0.5))
    result = estimate(read_photo(path), model, elevation=flat, reference=flat)
    assert result.scores["RMSE"] is None and result.scores["RMSE without bias"] is None
    assert any("no cell" in note for note in result.notes)


def test_heights_that_were_not_estimated_are_not_saved(tmp_path, model, flat):
    path = write_tiff(tmp_path / "a.tif", picture(60, 80).transpose(2, 0, 1),
                      transform=rasterio.transform.from_origin(499_600, 2_000_400, 12, 12))
    files = save(estimate(read_photo(path), model, elevation=flat), tmp_path / "out")
    assert "large_shapes" in files and "surface" not in files and "above_ground" not in files


def test_the_scene_is_also_a_3d_model_that_says_where_it_is(tmp_path, model, geotiff, flat):
    result = estimate(read_photo(geotiff), model, flat)
    path = save(result, tmp_path / "out")["model"]
    asset = glb(path)["about"]["asset"]
    assert path.name == "scene.glb"
    assert asset["extras"]["coordinates"] == "EPSG:32643"
    assert asset["extras"]["height_of_zero"] == pytest.approx(np.nanmin(result.surface), abs=0.01)
    photo = result.photo
    assert asset["extras"]["middle"] == pytest.approx(list(photo.transform * (120, 100)))
    assert asset["extras"]["heights_above"] == flat.datum


def test_no_3d_model_without_a_scale(tmp_path, model):
    """Such a file has metres, and nobody knows them here."""
    Image.fromarray(picture(200, 240)).save(tmp_path / "a.png")
    assert "model" not in save(estimate(read_photo(tmp_path / "a.png"), model), tmp_path / "out")
    known = save(estimate(read_photo(tmp_path / "a.png", 0.5), model), tmp_path / "out")
    assert "coordinates" not in glb(known["model"])["about"]["asset"]["extras"]


def test_a_photo_without_any_height_has_no_3d_model_but_all_the_rest(tmp_path, model):
    Image.fromarray(picture(200, 240)).save(tmp_path / "a.png")
    result = estimate(read_photo(tmp_path / "a.png", 0.5), model)
    result.above_ground[:] = np.nan
    files = save(result, tmp_path / "out")
    assert "above_ground" in files and "model" not in files


def test_a_photo_is_not_taken_for_an_elevation_model(geotiff):
    with pytest.raises(TerrainError, match="looks like a photo"):
        read_elevation(geotiff)


def test_only_the_area_around_the_photo_is_read(tmp_path, geotiff, monkeypatch):
    """A model of a whole state would not fit in memory."""
    wide = np.tile(np.arange(400, dtype=np.float32), (400, 1))
    path = write_tiff(tmp_path / "state.tif", wide[None],
                      transform=rasterio.transform.from_origin(494_000, 2_006_000, 30, 30))
    photo = read_photo(geotiff)
    part, whole = read_elevation(path, around=photo), read_elevation(path)
    assert part.heights.size < 0.02 * whole.heights.size
    for a, b in ((on_photo_grid(part, photo), on_photo_grid(whole, photo)),):
        assert np.allclose(a, b, atol=1e-3)
    far = write_tiff(tmp_path / "far.tif", wide[None],
                     transform=rasterio.transform.from_origin(100_000, 2_006_000, 30, 30))
    with pytest.raises(TerrainError, match="does not cover"):
        read_elevation(far, around=photo)


class Telling(Bright):
    """Also says that every height may be 3 m wrong, and how far things lean to the right."""

    sees_sharpness = False

    def __init__(self, lean):
        super().__init__()
        self.right = lean

    def everything(self, image):
        height = self.forward(image)
        return {"height": height, "spread": torch.full_like(height, 3.0),
                "lean": torch.tensor([[0.0, self.right]]).expand(len(image), 2)}


@pytest.fixture
def tower(tmp_path):
    """Half a metre per pixel. A red roof of 20 m, seen 10 m to the right of where it stands."""
    bands = np.zeros((3, 160, 200), np.uint8)
    bands[1:] = 90
    bands[0, 60:100, 80:120] = 255
    return write_tiff(tmp_path / "tower.tif", bands,
                      transform=rasterio.transform.from_origin(499_900, 2_000_100, 0.5, 0.5))


def test_a_network_that_knows_its_errors_gives_a_map_of_them(tmp_path, tower, flat):
    result = estimate(read_photo(tower), HeightModel(Telling(0.0), 0.5, "telling"), flat)
    with rasterio.open(save(result, tmp_path / "out")["uncertainty"]) as file:
        assert np.allclose(file.read(1), 3, atol=0.01) and file.units == ("metre",)


def test_the_3d_view_shows_the_map_of_errors(tmp_path, tower, flat):
    model = HeightModel(Telling(0.0), 0.5, "telling")
    page = view(estimate(read_photo(tower), model, flat), tmp_path / "view.html", "A tower")
    assert 'id="heights-spread"' in page.read_text("utf-8")


def test_a_network_that_does_not_know_its_errors_gives_no_map(tmp_path, model, tower, flat):
    assert "uncertainty" not in save(estimate(read_photo(tower), model, flat), tmp_path / "out")


def test_a_leaning_photo_is_reported_but_left_alone_unless_asked(tower, flat):
    model = HeightModel(Telling(0.5), 0.5, "telling")
    result = estimate(read_photo(tower), model, flat)
    assert any("27 degrees" in note for note in result.notes)
    assert result.above_ground[80, 115] > 15 and result.seen is None


def test_a_leaning_photo_is_put_upright_when_asked(tower, flat):
    photo = read_photo(tower)
    result = estimate(photo, HeightModel(Telling(0.5), 0.5, "telling"), flat, upright=True)
    assert (result.above_ground[65:95, 64:96] > 15).all()  # 20 m x 0.5 is 10 m, or 20 pixels
    assert (result.above_ground[65:95, 105:] < 5).all()
    assert (result.photo.rgb[65:95, 64:96, 0] > 200).all() and (photo.rgb[80, 65] < 100).all()
    assert not result.seen[80, 105:115].any() and result.seen[:, :50].all()
    assert any("upright" in note for note in result.notes)


@pytest.mark.parametrize("lean", [0.0, 0.05])
def test_a_photo_from_straight_above_is_not_changed_by_asking(tower, flat, lean):
    model = HeightModel(Telling(lean), 0.5, "telling")
    plain, asked = (estimate(read_photo(tower), model, flat, upright=u) for u in (False, True))
    assert np.array_equal(plain.surface, asked.surface) and asked.notes == plain.notes
    assert not any("degrees" in note for note in asked.notes)


def with_a_roof(photo, kind, surface=None):
    """A result with one bright, rough roof of 20 x 20 m on dark grass."""
    photo.rgb[:] = (70, 95, 60)
    photo.rgb[60:93, 60:93] = 190
    photo.rgb[60:93:5, 60:93] = 100
    above = np.zeros(photo.valid.shape, np.float32)
    above[60:93, 60:93] = 9
    return Result(photo, kind, above, surface=None if surface is None else above + surface,
                  datum="the sea")


def test_the_buildings_are_saved_as_a_map_and_a_table(tmp_path, geotiff):
    files = save(with_a_roof(read_photo(geotiff), "absolute", 300), tmp_path / "out")
    shapes = json.loads(files["buildings_map"].read_text("utf-8"))["features"]
    assert len(shapes) == 1 and shapes[0]["properties"]["top_level_m"] == pytest.approx(309, abs=1)
    assert shapes[0]["properties"]["levels_count_from"] == "the sea"
    assert files["buildings_table"].read_text("utf-8-sig").count("\n") == 2
    about = json.loads(files["about"].read_text("utf-8"))
    assert about["buildings"]["listed"] == 1 and "missing" in about["buildings"]["how"]


def test_relative_heights_give_no_list_of_buildings(tmp_path, geotiff):
    files = save(with_a_roof(read_photo(geotiff), "relative"), tmp_path / "out")
    assert not [name for name in files if "buildings" in name]
    assert json.loads(files["about"].read_text("utf-8"))["buildings"] is None
