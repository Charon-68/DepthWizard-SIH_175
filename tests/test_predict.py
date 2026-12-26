import json

import numpy as np
import pytest
import rasterio

from scripts import predict
from src import terrain
from src.height_model import HeightModel
from src.networks import build
from tests.test_photo import picture, write_tiff


@pytest.fixture
def files(tmp_path, monkeypatch):
    """A model file, a GeoTIFF, and no network at all."""
    model = tmp_path / "m.safetensors"
    HeightModel(build("unet", width=8), 0.5, "unet", {"width": 8}).save(model)
    photo = write_tiff(tmp_path / "town.tif", picture(120, 160).transpose(2, 0, 1))
    monkeypatch.setattr(terrain, "copernicus_address",
                        lambda name: "/vsicurl/http://127.0.0.1:9/none.tif")
    monkeypatch.setattr(predict, "CACHE", tmp_path / "cache")
    return model, photo, tmp_path / "out"


def run(files, *more):
    model, photo, out = files
    return predict.main([str(photo), "--model", str(model), "--out", str(out), "--device", "cpu",
                         "--no-view", *more])


def test_without_network_a_geotiff_still_gives_heights_above_ground(files, capsys):
    made = run(files)
    assert made["above_ground"].exists() and "surface" not in made
    said = capsys.readouterr().out
    assert "could not be reached" in said and "above ground" in said


def test_own_elevation_file_gives_absolute_heights_offline(files, tmp_path):
    hill = write_tiff(tmp_path / "dem.tif", np.full((1, 40, 40), 512, np.float32),
                      transform=rasterio.transform.from_origin(499_500, 2_000_500, 30, 30))
    made = run(files, "--dem", str(hill), "--reference", str(hill))
    with rasterio.open(made["surface"]) as file:
        assert abs(file.read(1).mean() - 512) < 1
    about = json.loads(made["about"].read_text("utf-8"))
    assert about["scores_against_reference"] is not None


@pytest.mark.parametrize("arguments, words", [
    (["--dem", "missing.tif"], "missing.tif"),
    (["--metres-per-pixel", "-3"], "metres per pixel"),
])
def test_mistakes_are_answered_in_one_line(files, arguments, words):
    with pytest.raises(SystemExit) as stop:
        run(files, *arguments)
    assert words in str(stop.value) and "\n" not in str(stop.value).strip()


def test_a_missing_photo_is_answered_in_one_line(files):
    with pytest.raises(SystemExit, match="No such file"):
        run((files[0], "nothing.png", files[2]))
