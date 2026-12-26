import json

import numpy as np
import pytest

from scripts import scenes_to_tiles
from src.crops import RandomCrops
from src.gamus_dataset import GamusHeightDataset
from tests.test_evaluate_scenes import scenes  # noqa: F401  (a fixture)


def convert(scenes, out):  # noqa: F811
    scenes_to_tiles.main(["--scenes", str(scenes), "--out", str(out)])


def test_a_scene_becomes_a_tile_with_its_own_scale(scenes, tmp_path):  # noqa: F811
    convert(scenes, tmp_path / "tiles")
    tile = GamusHeightDataset(tmp_path / "tiles", crop_size=None, split="val")[0]
    assert tile["sample_id"] == "CH_a" and tile["metres_per_pixel"] == 0.5
    assert tile["height"].max() == pytest.approx(12, abs=1e-3)  # above ground, not above the sea
    assert tile["height"][0, 100:140, 100:140].min() == pytest.approx(12, abs=1e-3)
    assert tile["height"][0, :90].max() == 0 and tile["mask"].all()
    assert (tile["class"] == 255).all()  # nobody labelled it, so class averages leave it out


def test_crops_mix_scenes_and_gamus_tiles_at_one_scale(scenes, tmp_path, make_tile):  # noqa: F811
    folder = scenes / "a"
    about = json.loads((folder / "scene.json").read_text("utf-8"))
    about["request"]["split"] = "train"
    (folder / "scene.json").write_text(json.dumps(about))
    root = make_tile("DC_00_00", size=256, height=np.full((256, 256), 3, np.float32))
    convert(scenes, root)
    crops = RandomCrops(root, 64, 0.5, 40, zoom=1.0, blur=0, recolour=False)
    assert {crops.place(i) for i in range(40)} == {"CH", "DC"}
    house = max(int((crops[i]["height"] > 11).sum()) for i in range(40) if crops.place(i) == "CH")
    assert 1200 < house <= 1600  # the 20 m house stays 40 pixels of 0.5 m wide


def test_the_final_test_scenes_never_become_training_tiles(scenes, tmp_path):  # noqa: F811
    convert(scenes, tmp_path / "tiles")
    names = {p.name for p in (tmp_path / "tiles").rglob("*.h5")}
    assert names and not any("CH_c_" in name for name in names)
