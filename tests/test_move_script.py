import os
import shutil
import subprocess
from pathlib import Path

import pytest

CODE = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("bash") or os.name == "nt", reason="needs bash")
WAITING = """11 interactive C2 2026-12-28T17:55:40
12 l40 C1 N/A
13 a40 C3 2026-12-28T18:00:00
14 l40 other-project 2026-12-29T00:00:00
15 l40 C4 2026-12-27T03:00:00"""


@pytest.mark.parametrize("answer, moved", [
    ("to start at 2026-12-27T04:11:56", ["11", "12"]),
    ("error: QOSGrpSubmitJobsLimit", []),
])
def test_only_own_runs_that_would_start_sooner_move_to_a40(tmp_path, answer, moved):
    commands = {
        "squeue": f"echo '{WAITING}'",
        "sbatch": f"echo '{answer}' >&2",
        "scontrol": 'echo "$*" >> moved.txt',
        "pgrep": "[ -e asked ] && exit 1; touch asked",  # the sending script runs, then has ended
    }
    for name, text in commands.items():
        (tmp_path / name).write_text(f"#!/bin/bash\n{text}\n")
        (tmp_path / name).chmod(0o755)
    subprocess.run(["bash", CODE / "cluster/move.sh"], cwd=tmp_path, check=True, timeout=30,
                   env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "PAUSE": "0"})
    lines = (tmp_path / "moved.txt").read_text("utf-8").splitlines() if moved else []
    assert lines == [f"update jobid={job} partition=a40 qos=a40" for job in moved]
    assert (tmp_path / "moved.txt").exists() == bool(moved)
