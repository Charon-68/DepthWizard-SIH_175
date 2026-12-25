from scripts.download_gamus_samples import choose_tiles, files_for

IDS = [f"{city}_{n:02d}_01" for city in ("DC", "NYC", "PHL") for n in range(20)]


def test_choice_takes_the_same_number_of_tiles_from_each_city():
    chosen = choose_tiles(IDS, per_city=4)
    assert len(chosen) == 12
    assert [sum(i.startswith(c) for i in chosen) for c in ("DC", "NYC", "PHL")] == [4, 4, 4]


def test_choice_is_repeatable_and_spread_over_the_city():
    chosen = [i for i in choose_tiles(IDS, per_city=4) if i.startswith("DC")]
    assert chosen == [i for i in choose_tiles(reversed(IDS), per_city=4) if i.startswith("DC")]
    # Neighbouring tiles look alike, so picking the first four would waste the download.
    assert chosen[0] == "DC_00_01" and int(chosen[-1].split("_")[1]) >= 14


def test_choice_copes_with_a_city_that_has_too_few_tiles():
    assert choose_tiles(["DC_00_01"], per_city=4) == ["DC_00_01"]


def test_every_tile_is_three_files_in_the_requested_split():
    assert files_for("DC_01_25_RGB.h5", "test") == [
        "images/test/DC_01_25_RGB.h5",
        "heights/test/DC_01_25_AGL.h5",
        "classes/test/DC_01_25_CLS.h5",
    ]


def test_new_york_photos_keep_their_own_file_name():
    assert files_for("NYC_22835_IMG.h5", "train")[:2] == [
        "images/train/NYC_22835_IMG.h5",
        "heights/train/NYC_22835_AGL.h5",
    ]
