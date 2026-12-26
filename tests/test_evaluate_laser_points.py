import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from scripts.evaluate_laser_points import ALONE, main, score
from src.terrain import Elevation
from tests.test_laser_points import EAST, NORTH, UTM, file


class Flat:
    """A network that sees one roof of 8 m, 20 m long, and otherwise nothing."""

    def look(self, image, pixel, **how):
        import torch
        height = torch.zeros(image.shape[1:])
        height[100:140] = 8
        return {"height": height}


@pytest.fixture
def places(tmp_path):
    folder = tmp_path / "places"
    folder.mkdir()
    rgb = np.random.default_rng(0).integers(1, 255, (3, 400, 200), np.uint8)
    with rasterio.open(folder / "kochi_1.tif", "w", driver="GTiff", count=3, height=400, width=200,
                       dtype="uint8", crs=UTM, transform=from_origin(EAST, NORTH, .5, .5)) as out:
        out.write(rgb)
    points = tmp_path / "points"
    points.mkdir()
    heights = np.full(400, 7.0)
    heights[100:140] = 15
    file(points / "a.json", heights)
    return folder, points


def terrain(photo):
    return Elevation(np.full((20, 20), 7, np.float32), UTM,
                     from_origin(EAST - 250, NORTH + 150, 30, 30), "test", zero="egm2008")


def test_ground_and_raised_pieces_are_scored_apart(places):
    folder, points = places
    scores = score([folder / "kochi_1.tif"], [points / "a.json"], {"flat": Flat()}, terrain)
    ground, raised = (scores[kind][ALONE].summary()["all"] for kind in ("ground", "raised"))
    assert ground["RMSE"] == pytest.approx(0, abs=0.02) and ground["pixels"] == 18
    assert raised["bias"] == pytest.approx(-8, abs=0.02) and raised["pixels"] == 2
    assert scores["raised"]["flat"].summary()["all"]["RMSE"] < 5  # the roof is seen
    assert scores["all"]["flat"].summary()["all"]["pixels"] == 20


def test_scores_are_not_made_twice(places, tmp_path):
    out = tmp_path / "scores.json"
    out.write_text(json.dumps({}))
    with pytest.raises(SystemExit, match="already holds scores"):
        main(["--photos", str(places[0]), "--points", str(places[1]), "--out", str(out), "m"])
