import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_judge import finished

CODE = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("bash") or os.name == "nt", reason="needs bash")
ERRORS = {"C1": 6.0, "C2": 5.9, "C3": 5.5, "C4": 5.45, "C5": 5.4}


@pytest.fixture
def cluster(tmp_path):
    """A folder as on the cluster, with commands that act as if every job ran at once."""
    photos = tmp_path / "data/training/images"
    for folder in ("logs", "bin", "venv/bin", photos / "train", photos / "val"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "code").symlink_to(CODE)
    (tmp_path / "venv/bin/activate").write_text("")
    (tmp_path / "logs/dw-convert-1.out").write_text("CONVERT FINISHED\n")
    for source in ("DC", "NYC", "PHL", "CH", "ARG", "JAX", "OMA", "NRW"):
        for i in range(200):
            (photos / f"train/{source}_{i}_RGB.h5").touch()
    for i in range(60):
        (photos / f"val/ATL_{i}_RGB.h5").touch()
    for name, error in ERRORS.items():
        finished(tmp_path / "ready", name, (error,) * 4, error)
    for i in "6789":
        finished(tmp_path / "ready", f"C{i}", (5.4,) * 4, 5.4)
    commands = {"python": f'exec "{sys.executable}" "$@"', "squeue": "exit 0", "sbatch": """
[ "$1" = --test-only ] && { echo "to start at 2026-12-27T00:00:00" >&2; exit 0; }
while [ "$1" != -J ]; do shift; done
echo "$2 ${*:4}" >> all_sent.txt
[ -e "cut_off_$2" ] && { rm "cut_off_$2"; exit 0; }
[ -e "broken_$2" ] && exit 0
cp -r "ready/$2" runs/; echo "RUN FINISHED" > "logs/$2-1.out\""""}
    (tmp_path / "runs").mkdir()
    for name, text in commands.items():
        (tmp_path / "bin" / name).write_text(f"#!/bin/bash\n{text}\n")
        (tmp_path / "bin" / name).chmod(0o755)

    def run(*steps):
        return subprocess.run(["bash", "code/cluster/compare.sh", *steps], cwd=tmp_path, text=True,
                              capture_output=True, timeout=60, env=os.environ | {
                                  "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "PAUSE": "0"})
    return tmp_path, run


def sent(folder):
    return [line.split()[0] for line in (folder / "all_sent.txt").read_text("utf-8").splitlines()]


def test_all_nine_runs_are_sent_by_the_rules(cluster):
    folder, run = cluster
    said = run("900", "800", "700", "600")
    assert "ALL NINE FINISHED" in said.stdout, said.stdout + said.stderr
    assert sent(folder) == [f"C{i}" for i in range(1, 10)]
    lines = (folder / "all_sent.txt").read_text("utf-8").splitlines()
    assert lines[2].endswith("--network da3-base --pretrained ../models/da3-base --steps 700")
    assert "da3-base" in lines[4] and "--bins 64" in lines[4]
    assert "da3-mono-large" in lines[8] and lines[8].endswith("--seed 2")


def test_a_run_that_was_cut_off_is_sent_again(cluster):
    folder, run = cluster
    (folder / "cut_off_C2").touch()
    assert "ALL NINE FINISHED" in run("900", "800", "700", "600").stdout
    assert sent(folder).count("C2") == 2 and sent(folder).count("C1") == 1


def test_a_run_that_fails_three_times_stops_everything(cluster):
    folder, run = cluster
    (folder / "broken_C2").touch()
    said = run("900", "800", "700", "600")
    assert said.returncode and "FAILED: C2" in said.stdout
    assert sent(folder).count("C2") == 3 and "C5" not in sent(folder)


def test_nothing_is_sent_without_the_photos_of_atlanta(cluster):
    folder, run = cluster
    (folder / "data/training/images/val/ATL_7_RGB.h5").unlink()
    said = run("900", "800", "700", "600")
    assert said.returncode and "FAILED: Atlanta has 59" in said.stdout
    assert not (folder / "all_sent.txt").exists()
