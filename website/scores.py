"""
Write the numbers of the accuracy section, so that nobody types them by hand.

    python -m website.scores ../experiments/scores/cluster/C5b

The page shows ../website/scores.json. These are the 12 Swiss validation scenes. The network was
never trained on them, but the choice between networks was made with them.
"""

import json
import sys
from pathlib import Path

from scripts.judge import ALONE, LANDSCAPES
from src.scores import TileScores

OUT = Path(__file__).parents[2] / "website" / "scores.json"


def collect(folder: Path) -> dict:
    scenes = json.loads((folder / "scenes.json").read_text("utf-8"))
    found = {}
    for question in ("against laser", "against SRTM"):
        ours = next(name for name in scenes[question] if name != ALONE)
        found[question] = {}
        for name, key in (("ours", ours), ("alone", ALONE)):
            scores = TileScores.from_json(scenes[question][key])
            rows = {place: scores.summary(place)["all"] for place in LANDSCAPES}
            rows["all"] = scores.summary()["all"]
            found[question][name] = {
                place: {k: round(row[k], 3) for k in ("RMSE", "MAE", "bias", "correlation")}
                for place, row in rows.items()
            }
    return found | {"network": folder.name, "split": scenes["split"]}


if __name__ == "__main__":
    result = collect(Path(sys.argv[1]))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1), "utf-8")
    for question in ("against laser", "against SRTM"):
        for place in (*LANDSCAPES, "all"):
            a, b = (result[question][who][place] for who in ("ours", "alone"))
            print(f"{question} {place:7} ours {a}  alone {b}")
