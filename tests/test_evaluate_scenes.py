import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts import evaluate_scenes
from src.scores import TileScores
from tests.test_evaluate import model_file
from tests.test_photo import picture, write_tiff


def write_layer(path, heights, pixel, left=500_000, top=2_000_000):
    with rasterio.open(path, "w", driver="GTiff", height=heights.shape[0], width=heights.shape[1],
                       count=1, dtype="float32", crs="EPSG:32643",
                       transform=from_origin(left, top, pixel, pixel)) as file:
        file.write(heights.astype(np.float32), 1)


@pytest.fixture
def scenes(tmp_path):
    """Two flat places at 100 m with one house of 12 m, which the 30 m elevation model misses."""
    for name, landscape, split in (("a", "urban", "val"), ("b", "hilly", "val"),
                                   ("c", "urban", "test")):
        folder = tmp_path / "scenes" / name
        folder.mkdir(parents=True)
        write_tiff(folder / "photo.tif", picture(240, 240).transpose(2, 0, 1),
                   transform=from_origin(500_000, 2_000_000, 0.5, 0.5))
        ground = np.full((240, 240), 100)
        house = ground.copy()
        house[100:140, 100:140] = 112
        write_layer(folder / "dsm.tif", house, 0.5)
        write_layer(folder / "dtm.tif", ground, 0.5)
        write_layer(folder / "dem.tif", np.full((12, 12), 102.0), 30, 499_880, 2_000_120)
        write_layer(folder / "srtm.tif", np.full((12, 12), 105.0), 30, 499_880, 2_000_120)
        (folder / "scene.json").write_text(json.dumps({
            "request": {"name": name, "landscape": landscape, "split": split},
            "height_system": {"egm2008_minus_national_predicted_m": 2.0}}))
    return tmp_path / "scenes"


def run(scenes, tmp_path, *more):
    model = model_file(tmp_path / "flat.safetensors", -9)  # says about 0 m everywhere
    evaluate_scenes.main([model, "--scenes", str(scenes), "--split", "val", "--device", "cpu",
                          "--out", str(tmp_path / "scores.json"), *more])
    return json.loads((tmp_path / "scores.json").read_text("utf-8"))


def test_scenes_are_scored_in_the_zero_level_of_the_elevation_model(scenes, tmp_path, capsys):
    saved = run(scenes, tmp_path)
    alone = TileScores.from_json(saved["against laser"]["elevation model alone"])
    house = 40 * 40 / 240**2
    assert alone.summary()["all"]["MAE"] == pytest.approx(12 * house, abs=0.02)
    assert alone.places() == ["hilly", "urban"] and len(alone.tiles) == 2
    ours = TileScores.from_json(saved["against laser"]["flat"])
    assert ours.summary()["all"]["MAE"] == pytest.approx(12 * house, abs=0.02)
    above = TileScores.from_json(saved["above ground"]["flat"])
    assert above.summary()["10 to 20 m"]["bias"] == pytest.approx(-12, abs=0.05)
    agree = TileScores.from_json(saved["against the elevation model"]["flat"])
    assert agree.summary()["all"]["RMSE"] == pytest.approx(0, abs=0.05)
    said = capsys.readouterr().out
    assert "consistency" in said and "hilly" in said


def test_scene_scores_are_not_made_twice(scenes, tmp_path):
    run(scenes, tmp_path)
    with pytest.raises(SystemExit, match="already"):
        run(scenes, tmp_path)


def test_missing_scenes_are_explained(tmp_path):
    with pytest.raises(SystemExit, match="fetch_scenes"):
        run(tmp_path / "nothing", tmp_path)


def test_srtm_is_an_independent_coarse_reference_in_its_own_zero_level(scenes, tmp_path):
    """SRTM counts from EGM96 and our heights from EGM2008, so its 105 m are converted first."""
    from src.datum import shift
    saved = run(scenes, tmp_path)
    alone = TileScores.from_json(saved["against SRTM"]["elevation model alone"]).summary()["all"]
    level = 105 + float(shift("egm96", "egm2008", 75.0, 18.09))
    assert alone["bias"] == pytest.approx(102 - level, abs=0.02)
    ours = TileScores.from_json(saved["against SRTM"]["flat"])
    assert ours.tiles.keys() == {"hilly_b", "urban_a"}


def test_photos_are_also_scored_when_reduced_to_larger_pixels(scenes, tmp_path, capsys):
    saved = run(scenes, tmp_path, "--also-at", "2", "10")
    for metres, pixels in ((2, 60 * 60), (10, 12 * 12)):
        for name in ("elevation model alone", "flat"):
            found = TileScores.from_json(saved[f"against laser, photo at {metres} m"][name])
            assert found.summary("urban")["all"]["pixels"] == pixels
            assert found.summary()["all"]["bias"] == pytest.approx(-12 * 40 * 40 / 240**2, abs=0.05)
    assert "resampled" in capsys.readouterr().out
