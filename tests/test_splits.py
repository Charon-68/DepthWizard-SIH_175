import json
from pathlib import Path

import pytest

from scripts.make_splits import choose, grid, is_near, spread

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
    listed = json.loads(LIST.read_text("utf-8"))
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


def test_more_training_tiles_leave_validation_and_test_alone():
    def dc(rows):
        return [f"DC_{row:02d}_{column:02d}_RGB.h5" for row in rows for column in range(12)]

    def nyc(columns):
        return [f"NYC_{column * 185 + row}_IMG.h5" for column in columns for row in range(9)]

    def phl(ids):
        return [f"PHL_{n}_RGB.h5" for n in ids]

    official = {"train": dc(range(8)) + nyc(range(124, 160)) + phl(range(0, 3000, 50)),
                "val": dc(range(7, 10)) + phl(range(2900, 3300, 50)),
                "test": dc(range(12, 20)) + nyc(range(100, 124)) + phl(range(4000, 7000, 50))}
    few, many = (choose(official, [], [], train_tiles=n) for n in (5, 9999))
    assert few["test"] == many["test"] and few["val"] == many["val"]
    assert len(few["train"]) == 15 < len(many["train"])
    held_out = [Path(n).name.rsplit("_", 1)[0] for n in many["val"] + many["test"]]
    for name in many["train"]:
        tile = Path(name).name.rsplit("_", 1)[0]
        assert not any(is_near(tile, other) for other in held_out)
