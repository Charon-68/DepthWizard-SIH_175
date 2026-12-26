"""
Compare finished training runs by the rules that were written down before any of them.

    python -m scripts.judge ../runs/C1 ../runs/C2 ../runs/C3 ../runs/C4      # smallest first

The rules are in docs/EXPERIMENTS.md under "Cluster runs". Five errors against laser are averaged:
the surface on four kinds of Swiss land, and the height above ground on satellite photos of
Atlanta. The American and German tiles are only reported, to notice harm.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.scores import TileScores

LANDSCAPES = ("urban", "sparse", "hilly", "forest")
ALONE = "elevation model alone"
LARGER = 0.03  # a larger network must be better by this share
HARM = 0.2  # metres that one landscape may get worse


@dataclass
class Run:
    name: str
    parts: dict[str, float]  # RMSE in metres
    guards: dict[str, float]

    @property
    def average(self) -> float:
        return float(np.mean(list(self.parts.values())))


def _rmse(scores: TileScores, places: tuple[str, ...]) -> float | None:
    """Each place counts equally."""
    there = [place for place in places if place in scores.places()]
    return float(np.mean([scores.summary(p)["all"]["RMSE"] for p in there])) if there else None


def read(folder: Path) -> Run:
    folder = Path(folder)
    try:
        laser = json.loads((folder / "scenes.json").read_text("utf-8"))["against laser"]
        tiles = TileScores.from_json(json.loads((folder / "val_scores.json").read_text("utf-8")))
    except FileNotFoundError as error:
        raise SystemExit(f"{folder.name} has no scores yet: {error.filename} is missing") from error
    name = next(name for name in laser if name != ALONE)
    swiss = TileScores.from_json(laser[name])
    parts = {place: _rmse(swiss, (place,)) for place in LANDSCAPES}
    parts["Atlanta"] = _rmse(tiles, ("ATL",))
    if missing := [part for part, value in parts.items() if value is None]:
        raise SystemExit(f"{folder.name} was not scored on: {', '.join(missing)}")
    guards = {"GAMUS": _rmse(tiles, ("DC", "NYC", "PHL")), "German": _rmse(tiles, ("NRW",))}
    return Run(folder.name, parts, {k: v for k, v in guards.items() if v is not None})


def larger_if_better(runs: list[Run]) -> Run:
    """`runs` from the smallest network to the largest. Larger is slower for whoever uses it."""
    best = runs[0]
    for run in runs[1:]:
        if run.average <= best.average * (1 - LARGER):
            best = run
    return best


def extras_help(plain: Run, extra: Run) -> bool:
    return extra.average < plain.average and all(
        extra.parts[part] <= plain.parts[part] + HARM for part in plain.parts)


def chance(groups: list[list[Run]]) -> float:
    """The largest difference between runs that differ only in their random start."""
    return max(max(r.average for r in runs) - min(r.average for r in runs) for runs in groups)


def better_than_chance(a: list[Run], b: list[Run]) -> list[Run] | None:
    """The better of two networks with several random starts each. None if that may be luck."""
    means = [float(np.mean([run.average for run in runs])) for runs in (a, b)]
    if abs(means[0] - means[1]) <= chance([a, b]):
        return None
    return a if means[0] < means[1] else b


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Compare finished training runs.")
    parser.add_argument("runs", type=Path, nargs="+", help="folders, smallest network first")
    runs = [read(folder) for folder in parser.parse_args(argv).runs]
    columns = [*runs[0].parts, "average", *runs[0].guards]
    print("RMSE in metres" + "".join(f"{column:>10}" for column in columns))
    for run in runs:
        values = {**run.parts, "average": run.average, **run.guards}
        print(f"{run.name:14}" + "".join(
            f"{values[c]:10.2f}" if c in values else f"{'-':>10}" for c in columns))
    if len(runs) > 1:
        print(f"By the rule of {LARGER:.0%}: {larger_if_better(runs).name}")


if __name__ == "__main__":
    main()
