import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name == "nt", reason="start.bat is tried by start_check.py")


def start(tmp_path, *versions):
    """Run start.sh where only these Pythons exist. They only write down who was asked to work."""
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("dirname", "cmp", "cp"):  # not all of /usr/bin: it may hold other Pythons
        (tools / name).symlink_to(shutil.which(name))
    for name, version in versions:
        minor = version.split(".")[1]
        python = tools / name
        # Answers the question for its version by the script's own words, and notes all else.
        python.write_text(f"""#!/bin/sh
if [ "$1" = -c ]; then
    exec "{sys.executable}" -c "import sys; sys.version_info = (3, {minor}); $2"
fi
echo "{name} $*" >> {tmp_path}/asked.txt
exit 9
""", "utf-8")
        python.chmod(0o755)
    folder = tmp_path / "repo"
    folder.mkdir()
    for name in ("start.sh", "requirements.txt"):
        (folder / name).write_bytes((REPO / name).read_bytes())
    done = subprocess.run(["/bin/sh", str(folder / "start.sh")], capture_output=True, text=True,
                          env={"PATH": str(tools)})
    asked = tmp_path / "asked.txt"
    return done, asked.read_text("utf-8") if asked.exists() else ""


def test_a_python_that_our_libraries_know_is_taken_before_the_newest(tmp_path):
    _, asked = start(tmp_path, ("python3", "3.15"), ("python3.14", "3.14"))
    assert asked.startswith("python3.14 -m venv")


def test_a_python_that_is_too_new_is_refused_in_plain_words(tmp_path):
    done, asked = start(tmp_path, ("python3", "3.15"))
    assert done.returncode == 1 and not asked
    assert "3.11 to 3.14" in done.stderr
