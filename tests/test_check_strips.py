import numpy as np
import pytest

from scripts.check_strips import find_strips, main
from src.crops import read_strips


def forest(seed=0, size=400):
    """Crowns of about 2 m with gaps between them, and small unevenness everywhere."""
    rng = np.random.default_rng(seed)
    coarse = np.kron(rng.uniform(0, 1, (size // 8, size // 8)) > 0.4, np.ones((8, 8)))
    return (coarse * rng.uniform(5, 15, (size, size)) + rng.normal(0, 0.05, (size, size))
            ).astype(np.float32)


def bridge(height, first, last, level=False):
    """What happened in Philadelphia: each row runs straight from one side to the other, or stays
    level and ends in a jump."""
    height = height.copy()
    share = np.zeros(last - first) if level else np.linspace(0, 1, last - first)
    height[:, first:last] = height[:, [first]] * (1 - share) + height[:, [last]] * share
    return height


@pytest.mark.parametrize("level", [False, True])
def test_an_upright_strip_is_found_where_it_is(level):
    (kind, first, last), = find_strips(bridge(forest(), 150, 200, level))
    assert kind == "columns" and 140 <= first <= 152 and 198 <= last <= 210


def test_a_sideways_strip_is_found_too():
    (kind, first, last), = find_strips(bridge(forest(1), 60, 130).T)
    assert kind == "rows" and 50 <= first <= 62 and 128 <= last <= 140


def test_two_strips_are_two():
    found = find_strips(bridge(bridge(forest(2), 40, 90), 300, 350))
    assert [kind for kind, *_ in found] == ["columns", "columns"]
    assert found[0][2] < 110 and found[1][1] > 280


def city():
    """Terraces along the street grid, as uneven as a real survey: a few centimetres."""
    height = np.random.default_rng(6).normal(0, 0.03, (400, 400)).astype(np.float32)
    for top in range(10, 390, 60):
        for left in range(10, 390, 130):
            height[top:top + 30, left:left + 110] += 9
            height[top + 10:top + 20, left:left + 110] += 3  # a ridge
    return height


@pytest.mark.parametrize("height", [
    forest(3), np.zeros((400, 400), np.float32), np.full((400, 400), np.nan, np.float32),
    np.where(np.arange(400) < 200, -5, forest(4)), city(), city().T,
], ids=["forest", "flat", "nothing measured", "half missing", "city", "turned city"])
def test_good_heights_have_no_strips(height):
    assert find_strips(height.astype(np.float32)) == []


def test_the_command_writes_a_list_that_can_be_read(make_tile):
    root = make_tile("PHL_7", size=400, height=bridge(forest(), 150, 200))
    make_tile("PHL_8", size=400, height=forest())
    out = root / "strips.txt"
    main(["--data", str(root), "--out", str(out)])
    found = read_strips(out)
    assert list(found) == ["PHL_7"] and found["PHL_7"][0][0] == "columns"
