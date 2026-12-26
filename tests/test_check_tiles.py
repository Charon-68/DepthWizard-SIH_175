import numpy as np

from scripts import check_tiles
from src.gamus_dataset import GamusHeightDataset


def test_tiles_with_erased_buildings_are_listed_and_then_left_out(make_tile, tmp_path):
    """Around the US Capitol the published heights say 0 where the photo shows large buildings."""
    classes = np.ones((64, 64), np.float32)
    classes[:32] = 3
    good = np.where(classes == 3, 9, 0).astype(np.float32)
    erased = good.copy()
    erased[:20] = 0
    make_tile("DC_01_01", height=good, cls=classes)
    make_tile("DC_02_02", height=np.zeros((64, 64), np.float32), cls=np.ones((64, 64)))
    root = make_tile("DC_44_37", height=erased, cls=classes)
    listed = tmp_path / "bad.txt"
    check_tiles.main(["--data", str(root), "--out", str(listed)])
    lines = [line for line in listed.read_text("utf-8").splitlines() if not line.startswith("#")]
    assert len(lines) == 1 and lines[0].startswith("DC_44_37 ") and "62%" in lines[0]
    assert GamusHeightDataset(root, crop_size=None, bad_tiles=listed).sample_ids == [
        "DC_01_01", "DC_02_02"]


def test_the_list_of_this_project_is_used_by_default(make_tile):
    root = make_tile("DC_44_37")
    make_tile("DC_01_01")
    assert GamusHeightDataset(root, crop_size=None).sample_ids == ["DC_01_01"]
