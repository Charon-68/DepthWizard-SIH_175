"""The commands and links that people copy from the documentation must be real."""

import argparse
import importlib
import json
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def text_of(path: Path) -> str:
    if path.suffix != ".ipynb":
        return path.read_text("utf-8")
    cells = json.loads(path.read_text("utf-8"))["cells"]
    text = "\n".join("".join(cell["source"]) for cell in cells)
    settings = dict(re.findall(r"^([A-Z_]+)\s*=\s*[\"']?([^\"'#\s]+)", text, re.M))
    several = {k: v.strip() for line in re.findall(r"^([A-Z_, ]+?)=([^#\n]+)", text, re.M)
               if "," in line[0] for k, v in zip(line[0].replace(" ", "").split(","),
                                                 line[1].split(","), strict=True)}
    return re.sub(r"{([A-Z_]+)}", lambda m: (settings | several)[m[1]], text)


def commands() -> list[tuple[str, str]]:
    found = []
    for path in [*PAGES, *NOTEBOOKS]:
        text = text_of(path).replace("\\\n", " ")
        for command in re.findall(r"-m (scripts\.[^\n`|]+)", text):
            found.append((path.name, command.split("#")[0].strip()))
    return found


class Accepted(Exception):
    pass


@pytest.mark.parametrize(("page", "command"), commands())
def test_every_command_exists_and_takes_these_options(page, command, monkeypatch):
    original = argparse.ArgumentParser.parse_args

    def only_check(self, args=None, namespace=None):
        original(self, args, namespace)
        raise Accepted

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", only_check)
    module, *arguments = shlex.split(command)
    with pytest.raises(Accepted):
        importlib.import_module(module).main(arguments)


@pytest.mark.parametrize("path", PAGES, ids=lambda p: p.name)
def test_every_link_to_a_file_leads_somewhere(path):
    text = path.read_text("utf-8")
    links = re.findall(r"\]\((?!https?:|#)([^)#\s]+)", text)
    links += re.findall(r"(?:src|srcset)=\"(?!https?:)([^\"]+)\"", text)
    missing = [link for link in links if not (path.parent / link).exists()]
    assert not missing
