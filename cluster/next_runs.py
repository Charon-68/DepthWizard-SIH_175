"""
Which training runs follow from the finished ones, by the rules in docs/EXPERIMENTS.md.

    python -m cluster.next_runs ../runs ../sent.txt

sent.txt holds one line for each run: its name, then what it was given (C1 --network ...). The
lines to send next are printed in the same form. Nothing is printed after C9: the final model is
not started by a program.
"""

import argparse
from pathlib import Path

from scripts.judge import extras_help, larger_if_better, read

FIRST = ("C1", "C2", "C3", "C4")  # the smallest network first
EXTRAS = "--bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness"


def next_runs(folder: Path, sent: dict[str, str]) -> dict[str, str]:
    if "C6" in sent:
        return {}
    first = [read(folder / name) for name in FIRST]
    chosen = larger_if_better(first)
    if "C5" not in sent:
        return {"C5": f"{sent[chosen.name]} {EXTRAS}"}
    extra = read(folder / "C5")
    if extras_help(chosen, extra):
        chosen = extra
    second = min((run for run in first if run is not chosen), key=lambda run: run.average)
    names = iter(("C6", "C7", "C8", "C9"))
    return {next(names): f"{sent[run.name]} --seed {seed}"
            for run in (chosen, second) for seed in (1, 2)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Name the training runs that come next.")
    parser.add_argument("runs", type=Path, help="folder with one folder for each run")
    parser.add_argument("sent", type=Path, help="text file with the runs so far")
    args = parser.parse_args(argv)
    lines = args.sent.read_text("utf-8").splitlines()
    sent = dict(line.split(maxsplit=1) for line in lines if line)
    for name, line in next_runs(args.runs, {n: s.strip() for n, s in sent.items()}).items():
        print(name, line)


if __name__ == "__main__":
    main()
