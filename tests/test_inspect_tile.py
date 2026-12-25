import numpy as np
import pytest

from scripts import inspect_tile


def test_a_tile_is_described_and_drawn(make_tile, tmp_path, capsys):
    height = np.zeros((64, 64), np.float32)
    height[:16], height[60:] = 8, -5
    classes = np.where(height == 8, 3, 1).astype(np.float32)
    root = make_tile("DC_00_00", height=height, cls=classes)
    out = tmp_path / "tile.png"
    inspect_tile.main(["DC_00_00", "--data", str(root), "--out", str(out)])
    shown = capsys.readouterr().out
    building = next(line for line in shown.splitlines() if line.startswith("building"))
    assert building.split() == ["building", "25.0%", "8.0", "8.0", "0.0%"]
    assert "not measured: 6.2%" in shown
    assert out.stat().st_size > 1000


def test_an_unknown_tile_is_explained(make_tile):
    root = make_tile("DC_00_00")
    with pytest.raises(SystemExit, match="DC_99_99"):
        inspect_tile.main(["DC_99_99", "--data", str(root)])
