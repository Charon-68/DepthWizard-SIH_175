import json

import numpy as np
import pytest

from scripts import judge
from src.scores import TileScores


def scores(errors: dict[str, float]) -> TileScores:
    """One tile per place, in which every height is wrong by the same number of metres."""
    made = TileScores()
    for place, error in errors.items():
        truth = np.arange(100.0).reshape(10, 10)
        made.add(f"{place}_1", truth + error, truth, np.ones((10, 10), bool))
    return made


def finished(root, name, swiss, atlanta, network="depth-anything", gamus=4.0, german=3.0):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "scenes.json").write_text(json.dumps({"split": "val", "against laser": {
        "elevation model alone": scores(dict.fromkeys(judge.LANDSCAPES, 9)).to_json(),
        name: scores(dict(zip(judge.LANDSCAPES, swiss, strict=True))).to_json()}}))
    (folder / "val_scores.json").write_text(json.dumps(scores(
        {"ATL": atlanta, "DC": gamus, "NYC": gamus, "PHL": gamus, "NRW": german, "CH": 50}
    ).to_json()))
    return folder


def test_the_average_of_five_errors_decides(tmp_path):
    run = judge.read(finished(tmp_path, "C1", (8, 2, 7, 7), 6))
    assert run.parts == pytest.approx({"urban": 8, "sparse": 2, "hilly": 7, "forest": 7,
                                       "Atlanta": 6})
    assert run.average == pytest.approx(6)
    assert run.guards == pytest.approx({"GAMUS": 4, "German": 3})  # reported, not in the average


def test_a_larger_network_needs_three_percent(tmp_path):
    small, base, large = (judge.read(finished(tmp_path, name, (e,) * 4, e))
                          for name, e in (("C1", 6.0), ("C2", 5.9), ("C3", 5.8)))
    assert judge.larger_if_better([small, base]).name == "C1"  # 1.7% better is not enough
    assert judge.larger_if_better([small, base, large]).name == "C3"  # 3.3% better than C1


def test_extras_stay_only_if_no_landscape_suffers(tmp_path):
    plain, good, harmful, worse = (
        judge.read(finished(tmp_path, name, swiss, 6)) for name, swiss in (
            ("plain", (8, 2, 7, 7)), ("good", (7.5, 2.1, 7, 7)), ("harmful", (6, 2.3, 7, 7)),
            ("worse", (8.1, 2, 7, 7))))
    assert judge.extras_help(plain, good)
    assert not judge.extras_help(plain, harmful)  # sparse land is 0.3 m worse
    assert not judge.extras_help(plain, worse)


def test_two_networks_closer_than_chance_count_as_equal(tmp_path):
    a, b = ([judge.read(finished(tmp_path, f"{n}{i}", (e,) * 4, e)) for i, e in enumerate(errors)]
            for n, errors in (("a", (6.0, 6.3, 6.1)), ("b", (6.1, 5.9, 6.0))))
    assert judge.chance([a, b]) == pytest.approx(0.3)
    assert judge.better_than_chance(a, b) is None
    c = [judge.read(finished(tmp_path, f"c{i}", (5.0,) * 4, 5.0)) for i in range(3)]
    assert judge.better_than_chance(a, c) == c


def test_a_run_without_scores_is_named(tmp_path):
    with pytest.raises(SystemExit, match="C9"):
        judge.main([str(tmp_path / "C9")])


def test_the_table_shows_every_run(tmp_path, capsys):
    folders = [finished(tmp_path, f"C{i}", (8 - i, 2, 7, 7), 6) for i in (1, 2)]
    judge.main([str(folder) for folder in folders])
    said = capsys.readouterr().out
    assert "C1" in said and "C2" in said and "5.80" in said and "5.60" in said
