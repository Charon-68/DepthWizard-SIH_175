"""
How sure is the difference between C10x and the elevation model alone at the open places in India?

    python ../experiments/scripts/india_range.py C10x

Uses what join_cache.py kept. Redraws whole squares near Kochi 2,000 times, because pieces inside a square
are alike. Imphal is one place, so blocks of 20 pieces along the laser lines are redrawn there: a rough range.
"""
import sys
from functools import cache
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, str(Path(__file__).parent))
import join_try
from join_try import KEPT, NAME, smooth, space


def two_ways(h, k, base, px):
    """Only the two that are compared: the other twenty take minutes."""
    yield "alone", base
    yield "now", base + h - smooth(h, px, join_try.B)


join_try.ways = two_ways
read = cache(lambda path: list(join_try_read(path)))  # every square asks for all files
join_try_read, join_try.read_beams = join_try.read_beams, read

light = Path("data/kerala/open_light")
points = sorted(light.glob("*.json"))
jobs = [(p.stem, light / f"{p.stem[7:]}.tif", points) for p in sorted((KEPT / NAME).glob("kerala_*.npz"))]
town = ("imphal", Path("data/imphal_laser/photo/imphal_all.tif"), sorted(Path("data/imphal_laser/points").glob("*.json")))
rng = np.random.default_rng(0)
*squares, imphal = [space(job)[1] for job in (*jobs, town)]
squares = [v for v in squares if v]
rms = lambda e: np.sqrt((e**2).mean())
for i, kind in enumerate(("ground", "raised")):
    whole = [(imphal["alone"][i], imphal["now"][i])]
    size = 20 if i == 0 else 1
    cut = [(a[k:k + size], b[k:k + size]) for a, b in whole for k in range(0, len(a), size)]
    for place, parts in (("Kochi", [(v["alone"][i], v["now"][i]) for v in squares if len(v["now"][i])]), ("Imphal", cut)):
        both = lambda some: rms(np.concatenate([b for _, b in some])) - rms(np.concatenate([a for a, _ in some]))
        draws = [both([parts[j] for j in rng.integers(len(parts), size=len(parts))]) for _ in range(2000)]
        low, high = np.percentile(draws, (2.5, 97.5))
        print(f"{place} {kind}: {sum(len(b) for _, b in parts)} pieces in {len(parts)} parts, C10x minus elevation model "
              f"{both(parts):+.2f} m ({low:+.2f} to {high:+.2f})")
