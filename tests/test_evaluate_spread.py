import json

import numpy as np
import pytest
import torch

from scripts import evaluate_spread


class Fixed:
    """Says 0 m everywhere, and is unsure by 1 m on the left half and by 4 m on the right."""

    def look(self, image, metres_per_pixel):
        spread = torch.ones(image.shape[-2:])
        spread[:, 32:] = 4
        return {"height": torch.zeros(image.shape[-2:]), "spread": spread}


@pytest.fixture
def tiles(make_tile):
    height = np.zeros((64, 64), np.float32)
    height[:16, :32] = 2  # a quarter of the left half is wrong by more than 1 m
    height[:32, 32:] = 6  # half of the right half is wrong by more than 4 m
    for city in ("DC_00_0", "PHL_0"):
        root = make_tile(city, split="val", height=height, cls=np.ones((64, 64), np.float32))
    return root


def test_counts_the_errors_that_are_smaller_than_the_stated_spread(tiles):
    found = evaluate_spread.score(tiles, "val", Fixed())
    assert found["all"]["inside"] == pytest.approx(0.625)
    assert set(found) == {"all", "DC", "PHL"}
    rows = {row["from"]: row for row in found["all"]["steps"]}
    assert rows[1]["inside"] == pytest.approx(0.75)
    assert rows[1]["error"] == pytest.approx(0.5)
    assert rows[1]["spread"] == pytest.approx(1)
    assert rows[4]["inside"] == pytest.approx(0.5)
    assert rows[4]["error"] == pytest.approx(3)
    assert sum(row["share"] for row in rows.values()) == pytest.approx(1)


def test_pixels_that_nobody_measured_do_not_count(make_tile):
    height = np.zeros((64, 64), np.float32)
    height[32:] = -5
    root = make_tile("DC_1", split="val", height=height, cls=np.ones((64, 64), np.float32))
    assert evaluate_spread.score(root, "val", Fixed())["all"]["pixels"] == 32 * 64


def test_a_network_without_spread_is_refused(tiles):
    class Silent:
        def look(self, image, metres_per_pixel):
            return {"height": torch.zeros(image.shape[-2:])}

    with pytest.raises(SystemExit, match="does not say how sure"):
        evaluate_spread.score(tiles, "val", Silent())


def test_the_test_tiles_cannot_be_asked_for():
    with pytest.raises(SystemExit):
        evaluate_spread.main(["a.safetensors", "--split", "test"])


def test_the_command_saves_what_it_found(tiles, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluate_spread.HeightModel, "load", lambda path, device: Fixed())
    out = tmp_path / "spread.json"
    evaluate_spread.main(["a.safetensors", "--data", str(tiles), "--out", str(out)])
    assert json.loads(out.read_text("utf-8"))["all"]["inside"] == pytest.approx(0.625)
    assert "62%" in capsys.readouterr().out
