import numpy as np
import pytest

from src.lean import straighten


def photograph(ground, lean):
    """What a satellite sees that looks from the side: tall things cover what lies behind them."""
    seen = np.full(ground.shape, -np.inf)
    rows, columns = np.indices(ground.shape)
    for level in np.arange(0, ground.max() + 0.25, 0.25):  # walls are seen too
        there = ground >= level
        r = np.round(rows[there] + lean[0] * level).astype(int)
        c = np.round(columns[there] + lean[1] * level).astype(int)
        inside = (r >= 0) & (r < len(ground)) & (c >= 0) & (c < ground.shape[1])
        height = np.minimum(ground[there], level + 0.25)
        np.maximum.at(seen, (r[inside], c[inside]), height[inside])
    return np.where(np.isfinite(seen), seen, 0)


@pytest.fixture
def town():
    ground = np.zeros((160, 200))
    ground[40:80, 50:80] = 30  # a tower
    ground[100:130, 90:150] = 8  # a hall
    ground += np.linspace(0, 1, 200)
    return ground


@pytest.mark.parametrize("lean", [(0.0, 0.8), (-0.6, 0.4), (0.5, -0.5), (0.9, 0.0)])
def test_roofs_return_to_their_foot(town, lean):
    photo = photograph(town, lean)
    before = np.abs(photo - town)
    found = straighten(photo, lean)
    after = np.abs(found.height - town)
    assert (after[found.seen] > 2).mean() < 0.01 < 0.05 < (before > 2).mean()
    assert np.sqrt((after ** 2).mean()) < np.sqrt((before ** 2).mean()) / 3


def test_ground_behind_a_tower_is_marked_as_not_seen_and_takes_the_height_next_to_it(town):
    found = straighten(photograph(town, (0, 0.8)), (0, 0.8))
    assert not found.seen[50:70, 83:100].any()  # the tower leans 24 pixels to the right
    assert found.seen[50:70, 52:78].all() and found.seen[:, 110:].mean() > 0.95
    assert np.abs(found.height[50:70, 83:100]).max() < 2


def test_a_photo_from_straight_above_stays_exactly_as_it_is(town):
    found = straighten(town, (0.0, 0.0))
    assert np.array_equal(found.height, town) and found.seen.all()
    assert np.array_equal(found.take(town), town)


def test_the_colours_move_with_the_roofs(town):
    lean = (0, 0.8)
    photo = photograph(town, lean)
    colour = np.where(photo > 28, 200, 50).astype(np.uint8)[..., None].repeat(3, 2)
    moved = straighten(photo, lean).take(colour)
    assert moved.dtype == np.uint8 and moved.shape == colour.shape
    assert (moved[42:78, 53:77] == 200).mean() > 0.97 and (moved[42:78, 84:] == 50).mean() > 0.97


def test_unknown_heights_stay_unknown(town):
    photo = photograph(town, (0, 0.8))
    photo[:, 170:] = np.nan
    found = straighten(photo, (0, 0.8))
    assert np.isnan(found.height[:, 175:]).all() and np.isfinite(found.height[:, :165]).all()


def test_heights_with_a_steady_offset_are_refused_by_name():
    with pytest.raises(ValueError, match="above ground"):
        straighten(np.full((20, 20), 900.0), (0, 0.5))
