import pytest

from cluster.next_runs import EXTRAS, main, next_runs
from tests.test_judge import finished

SENT = {f"C{i}": f"--network net{i} --steps {i}000" for i in (1, 2, 3, 4)}


def runs(root, **errors):
    for name, error in errors.items():
        finished(root, name, (error,) * 4, error)
    return root


def test_the_chosen_network_is_trained_again_with_the_extras(tmp_path):
    folder = runs(tmp_path, C1=6.0, C2=5.9, C3=5.5, C4=5.45)  # C4 is not 3% better than C3
    assert next_runs(folder, SENT) == {"C5": f"{SENT['C3']} {EXTRAS}"}


def test_the_best_two_get_two_more_random_starts(tmp_path):
    sent = SENT | {"C5": f"{SENT['C3']} {EXTRAS}"}
    folder = runs(tmp_path, C1=6.0, C2=5.9, C3=5.5, C4=5.45, C5=5.4)  # C5 helps
    assert next_runs(folder, sent) == {
        "C6": f"{sent['C5']} --seed 1", "C7": f"{sent['C5']} --seed 2",
        "C8": f"{sent['C4']} --seed 1", "C9": f"{sent['C4']} --seed 2"}


def test_extras_that_do_not_help_are_not_repeated(tmp_path):
    sent = SENT | {"C5": f"{SENT['C1']} {EXTRAS}"}
    folder = runs(tmp_path, C1=6.0, C2=5.95, C3=6.2, C4=6.3)
    finished(folder, "C5", (5, 6.3, 5, 5), 5)  # lower average, but sparse land is 0.3 m worse
    again = next_runs(folder, sent)
    assert [again[name] for name in ("C6", "C8")] == [f"{sent['C1']} --seed 1",
                                                      f"{sent['C2']} --seed 1"]


def test_nothing_follows_c9(tmp_path):
    assert next_runs(tmp_path, SENT | dict.fromkeys(("C5", "C6", "C7", "C8", "C9"), "")) == {}


def test_a_missing_score_stops_everything(tmp_path):
    with pytest.raises(SystemExit, match="C4 has no scores yet"):
        next_runs(runs(tmp_path, C1=6, C2=6, C3=6), SENT)


def test_the_list_of_runs_is_read_and_answered_line_by_line(tmp_path, capsys):
    runs(tmp_path, C1=6.0, C2=5.0, C3=5.0, C4=5.0)
    (tmp_path / "sent.txt").write_text("".join(f"{n} {line}\n" for n, line in SENT.items()))
    main([str(tmp_path), str(tmp_path / "sent.txt")])
    assert capsys.readouterr().out == f"C5 {SENT['C2']} {EXTRAS}\n"
