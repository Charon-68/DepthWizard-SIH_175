import h5py
import numpy as np
import pytest
import torch

from src.crops import UNKNOWN, RandomCrops, recolour


@pytest.fixture
def tiles(make_tile):
    """Two cities. Red and green hold each pixel's row and column, and so does the height."""
    for name, suffix in (("DC_01_01", "RGB"), ("NYC_00200", "IMG")):
        root = make_tile(name, size=240, photo_suffix=suffix)
    return root


def crops(root, **changes):
    options = {"size": 32, "pixel": 0.5, "count": 40, "seed": 3, "recolour": False, "blur": 0.0}
    return RandomCrops(root, **{**options, **changes})


def test_photo_and_height_stay_aligned_through_zoom_turns_and_flips(tiles):
    turned = set()
    for sample in crops(tiles):
        image, height, mask = sample["image"], sample["height"], sample["mask"]
        assert image.shape == (3, 32, 32) and height.shape == mask.shape == (1, 32, 32)
        rows, cols = image[0] * 255, image[1] * 255
        # The test tile's height is row * 240 + column, so the height names the photo pixel.
        assert abs(rows - (height[0] // 240)).max() <= 2
        assert abs(cols - (height[0] % 240))[1:-1, 1:-1].median() <= 2
        turned.add((bool(rows[0, 0] < rows[-1, 0]), bool(cols[0, 0] < cols[0, -1]),
                    bool(abs(rows[0, 0] - rows[0, -1]) > 4)))
    assert len(turned) >= 6  # of the 8 ways to lay a square


def test_a_crop_covers_the_right_piece_of_ground(tiles):
    """32 pixels of 0.5 m are 16 m, which is 64 pixels of a 0.25 m tile."""
    spans = [float(s["height"].max() // 240 - s["height"].min() // 240)
             for s in crops(tiles, zoom=1.0)]
    assert 61 <= np.median(spans) <= 64


def test_every_crop_depends_only_on_seed_and_number(tiles):
    first, again, other = crops(tiles), crops(tiles), crops(tiles, seed=4)
    for i in (0, 17, 39):  # so a stopped run can resume at any step with the same data
        assert torch.equal(first[i]["image"], again[i]["image"])
        assert torch.equal(first[i]["height"], again[i]["height"])
    assert any(not torch.equal(first[i]["height"], other[i]["height"]) for i in range(5))


def test_missing_heights_stay_masked(make_tile):
    height = np.full((240, 240), 7, np.float32)
    height[:, :120] = -5
    root = make_tile("DC_02_02", size=240, height=height)
    seen = 0
    for sample in crops(root):
        assert (sample["height"][sample["mask"]] == 7).all()
        seen += int((~sample["mask"]).sum())
    assert seen > 0


def test_cities_are_drawn_equally_often_however_many_tiles_they_have(make_tile):
    for i in range(9):
        root = make_tile(f"PHL_{i:04d}", size=240)
    make_tile("DC_01_01", size=240)
    drawn = [crops(root, count=400).place(i) for i in range(400)]
    assert 160 <= drawn.count("DC") <= 240


def test_tall_crops_are_drawn_more_often_when_asked(make_tile):
    height = np.zeros((240, 240), np.float32)
    height[180:, 180:] = 50  # one tower in the corner
    root = make_tile("DC_03_03", size=240, height=height)
    share = [np.mean([float(s["height"].max()) > 40 for s in crops(root, count=150, tall=tall)])
             for tall in (0.0, 1.0)]
    assert share[1] > share[0] * 1.5


def test_recolouring_and_blur_change_the_photo_but_not_the_heights(tiles):
    plain, changed = crops(tiles), crops(tiles, recolour=True, blur=1.0)
    for i in range(6):
        assert torch.equal(plain[i]["height"], changed[i]["height"])
        assert not torch.equal(plain[i]["image"], changed[i]["image"])
        assert 0 <= changed[i]["image"].min() and changed[i]["image"].max() <= 1


def test_ground_measured_just_below_zero_counts_as_zero(make_tile):
    """The same rule as in scoring. New York's ground is often a few centimetres below zero."""
    root = make_tile("NYC_00300", size=240, height=np.full((240, 240), -0.4, np.float32))
    sample = crops(root)[0]
    assert sample["mask"].all() and (sample["height"] == 0).all()


def test_colours_go_from_none_to_strong():
    """Some satellites see in grey only, so the network must not depend on colour."""
    red_on_green = torch.zeros(3, 8, 8)
    red_on_green[0, :, :4], red_on_green[1, :, 4:] = 0.6, 0.5
    strengths = []
    for seed in range(60):
        changed = recolour(red_on_green, np.random.default_rng(seed))
        strengths.append(float((changed.amax(0) - changed.amin(0)).mean()))
    grey = np.mean(np.array(strengths) < 1e-6)
    assert 0.03 < grey < 0.3 and max(strengths) > 0.5


def mark(root, name, **attributes):
    """Write what a converted tile knows about its photo."""
    for path in root.glob(f"images/train/{name}_*.h5"):
        with h5py.File(path, "a") as file:
            file["image"].attrs.update(attributes)


def test_sources_can_be_given_their_share(make_tile):
    for i in range(3):
        root = make_tile(f"DC_0{i}_01", size=240)
        make_tile(f"CH_{i}", size=240)
        make_tile(f"OMA_{i}", size=240)
    drawn = [crops(root, count=600, shares={"CH": 2, "OMA": 0}).place(i) for i in range(600)]
    assert drawn.count("OMA") == 0
    assert 340 <= drawn.count("CH") <= 460  # two thirds


def test_a_share_for_a_source_that_is_not_there_is_refused(tiles):
    with pytest.raises(ValueError, match="XY"):
        crops(tiles, shares={"XY": 2})


def test_the_lean_of_a_photo_turns_with_the_crop(make_tile):
    """Towers lean. Where the top lies, seen from the foot, must match the lean that is given."""
    size, shift = 240, (24, -12)  # a 10 m pole: its top is 24 pixels down and 12 to the left
    rgb = np.zeros((size, size, 3), np.uint8)
    rgb[112:120, 116:124, 0] = 255  # foot in red, top in green
    rgb[112 + shift[0]:120 + shift[0], 116 + shift[1]:124 + shift[1], 1] = 255
    root = make_tile("OMA_1", size=size, rgb=rgb)
    mark(root, "OMA_1", lean=[shift[0] / 10, shift[1] / 10])
    seen = set()
    for sample in crops(root, size=120, count=30, zoom=1.0):
        foot, top = (np.argwhere(sample["image"][c].numpy() > 0.5) for c in (0, 1))
        if min(len(foot), len(top)) < 12:
            continue  # cut off by the edge
        expected = sample["lean"].numpy() * 10 / 0.5  # 10 m tall, 0.5 m pixels
        assert np.abs(top.mean(0) - foot.mean(0) - expected).max() < 1
        seen.add(tuple(np.round(expected)))
    assert len(seen) >= 6  # of the 8 ways to lay a square


def test_an_unknown_lean_is_not_called_straight(tiles):
    assert all(sample["lean"].isnan().all() for sample in crops(tiles, count=4))


def test_buildings_and_trees_are_told_apart_and_unknown_stays_unknown(make_tile):
    cls = np.full((240, 240), 255, np.uint8)
    cls[:, :60], cls[:, 60:120], cls[:, 120:180] = 5, 3, 6  # road, building, tree
    root = make_tile("DC_05_05", size=240, cls=cls, height=(cls * 1.0).astype(np.float32))
    seen = set()
    for sample in crops(root, kinds=True):
        for code, kind in ((5, 0), (3, 1), (6, 2), (255, UNKNOWN)):
            here = sample["height"] == code
            assert (sample["kind"][here] == kind).all()
            seen |= {code} if here.any() else set()
    assert len(seen) == 4


def test_a_crop_says_how_sharp_its_photo_is(make_tile):
    fine, coarse = make_tile("DC_01_01", size=240), make_tile("NRW_1", size=240)
    mark(coarse, "NRW_1", metres_per_pixel=1.0)
    for i, sample in enumerate(data := crops(fine, zoom=1.0)):
        assert float(sample["sharpness"]) == (1.0 if data.place(i) == "NRW" else 0.5)
    blurred = [float(s["sharpness"]) for s in crops(fine, blur=1.0, coarsest=8, count=200)]
    assert min(blurred) >= 0.6 and 5 < max(blurred) <= 8


def test_tall_places_are_looked_up_only_once(make_tile, monkeypatch):
    root = make_tile("DC_03_03", size=240)
    first = crops(root, tall=1.0)
    monkeypatch.setattr(RandomCrops, "_tallness", lambda *a: pytest.fail("read again"))
    assert np.array_equal(crops(root, tall=1.0).tallness["DC_03_03"], first.tallness["DC_03_03"])
    monkeypatch.undo()
    make_tile("DC_03_03", size=240, height=np.full((240, 240), 9, np.float32))
    assert (crops(root, tall=1.0).tallness["DC_03_03"] == 9).all()  # a new file is noticed


def test_heights_in_a_faulty_strip_count_as_missing(make_tile, tmp_path):
    height = np.full((240, 240), 7, np.float32)
    height[:, 100:140] = height[30:50] = 99  # upright and sideways
    root = make_tile("PHL_1", size=240, height=height)
    strips = tmp_path / "strips.txt"
    strips.write_text("# a remark\nPHL_1 columns 100 140\nPHL_1 rows 30 50\nPHL_2 rows 0 9\n")
    faulty = [bool((s["height"][s["mask"]] == 99).any()) for s in crops(root)]
    clean = [set(s["height"][s["mask"]].tolist()) for s in crops(root, strips=strips)]
    assert any(faulty) and set.union(*clean) == {7.0}
    kept = [float(s["mask"].float().mean()) for s in crops(root, strips=strips)]
    assert 0.5 < np.mean(kept) < 0.99  # everything beside the strips still teaches


def test_a_list_of_strips_that_is_not_there_is_an_error(tiles, tmp_path):
    with pytest.raises(FileNotFoundError):  # or the faults would come back unnoticed
        crops(tiles, strips=tmp_path / "none.txt")
