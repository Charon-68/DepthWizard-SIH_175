import json
from pathlib import Path

import pytest

from scripts.make_splits import grid, is_near, spread

LIST = Path(__file__).resolve().parents[1] / "splits" / "v2.json"


def test_near_means_touching_on_the_grid_even_across_a_corner():
    assert is_near("DC_10_10", "DC_11_11") and is_near("DC_10_10", "DC_10_10")
    assert not is_near("DC_10_10", "DC_10_12")
    assert not is_near("DC_10_10", "PHL_1010")


def test_dc_ids_are_row_and_column():
    assert grid("DC_03_26") == ("DC", 3, 26)


def test_spread_is_even_and_repeatable():
    assert spread(list(range(10)), 5) == [0, 2, 4, 6, 8]
    assert spread([1, 2], 5) == [1, 2]


@pytest.fixture(scope="module")
def tiles():
    listed = json.loads(LIST.read_text())
    return {split: [Path(n).name.rsplit("_", 1)[0] for n in listed[split]]
            for split in ("train", "val", "test")}, listed


def test_no_tile_is_in_two_splits_or_touches_the_final_test(tiles):
    ids, _ = tiles
    assert not set(ids["train"]) & set(ids["val"]) and not set(ids["train"]) & set(ids["test"])
    for held_out in ("val", "test"):
        for tile in ids[held_out]:
            assert not [other for other in ids["train"] if is_near(tile, other)]
    for tile in ids["test"]:
        assert not [other for other in ids["val"] if is_near(tile, other)]


def test_the_final_test_was_never_scored_before(tiles):
    ids, listed = tiles
    assert len(listed["scored_before"]) == 18
    assert not set(ids["test"]) & set(listed["scored_before"])
    assert all(name.startswith("test/") for name in listed["test"])


def test_every_city_is_in_every_split(tiles):
    ids, _ = tiles
    for split in ids.values():
        assert {i.split("_")[0] for i in split} == {"DC", "NYC", "PHL"}
