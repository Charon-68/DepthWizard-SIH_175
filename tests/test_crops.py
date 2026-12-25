import numpy as np
import pytest
import torch

from src.crops import RandomCrops, recolour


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
