"""
Compare ways of joining photo heights h with the elevation model C, on what join_cache.py kept.

    python ../experiments/scripts/join_try.py NAME

Now: surface = C + h - blur(h, 30 m). Swiss validation scenes against laser (RMSE per landscape),
Imphal and open Kerala squares against laser points from space (ground and raised pieces).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.laser_points import pieces, read_beams, sample
from src.photo import read_photo
from src.terrain import smooth

KEPT, NAME = Path("../experiments/cache"), sys.argv[1]
PIXEL = float(sys.argv[2]) if len(sys.argv) > 2 else None
WORLD = KEPT / (f"world_{PIXEL}" if PIXEL else "world")
B = 30.0


def ways(h, k, base, px):
    """name -> surface. k: shares of ground, building, tree or None."""
    s = lambda a, w=B: smooth(a, px, w)
    wide = s(h)
    yield "alone", base
    yield "now", base + h - wide
    for a in (.7, .8, .9):
        yield f"take away {a}", base + h - a * wide
    for g in (.7, .8, .9):
        yield f"detail x {g}", base + g * (h - wide)
    for w in (20, 45, 60):
        yield f"blur {w} m", base + h - s(h, w)
    for t in (.5, 1, 2):
        f = np.maximum(h - t, 0)
        yield f"heights minus {t} m", base + f - s(f)
    for t in (1, 2):
        f = np.where(h < t, 0, h)
        yield f"under {t} m is 0", base + f - s(f)
    if k is not None:
        thing = 1 - k[..., 0]
        yield "x share of things", base + thing * h - s(thing * h)
        hard = np.where(thing > .5, h, 0)
        yield "only on things", base + hard - s(hard)
        yield "things, take 0.8", base + thing * h - .8 * s(thing * h)
    for m in (1, 2, 4):  # trust the detail only where there is something tall around
        trust = np.clip(wide / m, 0, 1)
        yield f"trust from {m} m", base + trust * (h - wide)


def load(name):
    world, told = np.load(WORLD / f"{name}.npz"), np.load(KEPT / NAME / f"{name}.npz")
    h = np.where(told["valid"], told["h"].astype("f4"), np.nan)
    return world, h, told["kinds"].astype("f4") / 255 if "kinds" in told else None


def swiss(name):
    world, h, k = load(name)
    laser, flat = world["laser"], world["laser"] - world["bare"] < .5
    out = {}
    for way, surface in ways(h, k, world["base"], (PIXEL or .5,) * 2):
        e = surface - laser
        ok = np.isfinite(e)
        out[way] = (float(np.sqrt((e[ok] ** 2).mean())), float(np.abs(e[ok]).mean()), float(e[ok & flat].mean()))
    return name, out


def space(job):
    name, path, points = job
    photo = read_photo(path)
    found = pieces([b for p in points for b in read_beams(p)], photo)
    if not found:
        return name, {}
    world, h, k = load(name)
    laser, raised = np.array([p.height for p in found]), np.array([p.raised for p in found])
    return name, {way: [(sample(surface, found) - laser)[keep] for keep in (~raised, raised)]
                  for way, surface in ways(h, k, world["base"], photo.pixel)}


if __name__ == "__main__":
    scenes = sorted(p.stem for p in (KEPT / NAME).glob("ch_*.npz"))
    if len(scenes) != 12:
        raise SystemExit(f"only {len(scenes)} of 12 Swiss scenes: averages would not be comparable")
    jobs = []
    if (KEPT / NAME / "imphal.npz").exists():
        jobs.append(("imphal", Path("data/imphal_laser/photo/imphal_all.tif"), sorted(Path("data/imphal_laser/points").glob("*.json"))))
    light = Path("data/kerala/open_light")
    points = sorted(light.glob("*.json"))
    if points:
        jobs += [(p.stem, light / f"{p.stem[7:]}.tif", points) for p in sorted((KEPT / NAME).glob("kerala_*.npz"))]
    with ProcessPoolExecutor(4) as pool:
        a, b = list(pool.map(swiss, scenes)), dict(pool.map(space, jobs))
    rms = lambda e: np.sqrt((e ** 2).mean()) if len(e) else np.nan
    kerala = [v for n, v in b.items() if n != "imphal" and v]
    print(f"{'':22}{'Swiss':>7}{'urban':>7}{'sparse':>7}{'hilly':>7}{'forest':>7}{'MAE':>6}{'open':>7} | Imphal ground raised | Kerala ground raised")
    table = {}
    for way in a[0][1]:
        kind = {l: np.mean([o[way][0] for n, o in a if f"_{l}_" in n]) for l in ("urban", "sparse", "hilly", "forest")}
        row = [np.mean(list(kind.values())), *kind.values(), np.mean([o[way][1] for _, o in a]), np.mean([o[way][2] for _, o in a])]
        row += [rms(e) for e in b["imphal"][way]] if "imphal" in b else [np.nan] * 2
        row += [rms(np.concatenate([v[way][i] for v in kerala])) for i in (0, 1)] if kerala else [np.nan] * 2
        table[way] = [round(float(v), 3) for v in row]
        print(f"{way:22}" + "".join(f"{v:7.2f}" for v in row[:5]) + f"{row[5]:6.2f}{row[6]:+7.2f} | {row[7]:13.2f}{row[8]:7.2f} | {row[9]:13.2f}{row[10]:7.2f}")
    Path(f"../experiments/scores/join_{NAME}.json").write_text(json.dumps(table, indent=1))
