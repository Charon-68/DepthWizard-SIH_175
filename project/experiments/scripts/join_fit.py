"""
Fit the way of joining: surface - C = sum of weight x part. Parts are the photo heights of buildings,
trees and open ground, each as it is and blurred over 30 m.

    python ../experiments/scripts/join_fit.py NAME

Every Swiss validation scene is scored with weights fitted on the other eleven (each landscape counts
the same). Imphal and Kerala are never fitted, only looked at, with the weights of all twelve.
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


def parts(name, px=(.5, .5)):
    world, told = np.load(KEPT / "world" / f"{name}.npz"), np.load(KEPT / NAME / f"{name}.npz")
    h = np.where(told["valid"], told["h"].astype("f4"), np.nan)
    k = told["kinds"].astype("f4") / 255
    k /= k.sum(-1, keepdims=True).clip(1e-6)
    each = {"g": h * k[..., 0], "b": h * k[..., 1], "t": h * k[..., 2], "h": h}
    each |= {n + "~": smooth(v, px, 30) for n, v in list(each.items())}
    gate = h / (1 + np.exp(-(h - 2) / .5))
    each["f"], each["f~"] = gate, smooth(gate, px, 30)
    each["q"] = np.maximum(h - 15, 0) * k[..., 1]  # more for tall buildings
    each["q~"] = smooth(each["q"], px, 30)
    each["b-"], each["t-"], each["h-"], each["f-"] = (each[n] - each[n + "~"] for n in "bthf")
    return world, each


RECIPES = {
    "a h - b blur": ["h", "h~"],
    "gate: a f - b blur": ["f", "f~"],
    "b, t: detail + share": ["b-", "t-", "b~", "t~"],
    "b, t, g all free": ["b", "t", "g", "b~", "t~", "g~"],
    "b, t free": ["b", "t", "b~", "t~"],
    "b, t free, tall": ["b", "t", "b~", "t~", "q", "q~"],
}
ALL = sorted({p for r in RECIPES.values() for p in r})


def sums(name):
    world, each = parts(name)
    y = world["laser"] - world["base"]
    X = np.stack([each[p] for p in ALL], -1)
    ok = np.isfinite(y) & np.isfinite(X).all(-1)
    X, y = X[ok].astype("f8"), y[ok].astype("f8")
    now = np.sqrt(((each["h-"][ok] - y) ** 2).mean())
    return name, X.T @ X / len(y), X.T @ y / len(y), (y @ y) / len(y), now


def space(job):
    name, path, points, weights = job
    photo = read_photo(path)
    found = pieces([b for p in points for b in read_beams(p)], photo)
    if not found:
        return name, None
    world, each = parts(name, photo.pixel)
    laser, raised = np.array([p.height for p in found]), np.array([p.raised for p in found])
    out = {"alone": sample(world["base"], found) - laser, "now": sample(world["base"] + each["h-"], found) - laser}
    for r, w in weights.items():
        out[r] = sample(world["base"] + sum(v * each[p] for p, v in zip(RECIPES[r], w)), found) - laser
    return name, {n: [e[~raised], e[raised]] for n, e in out.items()}


if __name__ == "__main__":
    lands = ("urban", "sparse", "hilly", "forest")
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(sums, sorted(p.stem for p in (KEPT / NAME).glob("ch_*.npz"))))
        weights, rows = {}, {"now": [d[4] for d in data], "alone": [d[3] ** .5 for d in data]}
        for r, names in RECIPES.items():
            at = [ALL.index(n) for n in names]
            fit = lambda some: np.linalg.solve(sum(d[1][np.ix_(at, at)] / d[3] for d in some) + 1e-6 * np.eye(len(at)),
                                               sum(d[2][at] / d[3] for d in some))
            rows[r] = []
            for one in data:
                w = fit([d for d in data if d is not one])
                rows[r].append(float(np.sqrt(w @ one[1][np.ix_(at, at)] @ w - 2 * w @ one[2][at] + one[3])))
            weights[r] = fit(data)
        jobs = [("imphal", Path("data/imphal_laser/photo/imphal_all.tif"), sorted(Path("data/imphal_laser/points").glob("*.json")), weights)]
        light = Path("data/kerala/open_light")
        points = sorted(light.glob("*.json"))
        if points:
            jobs += [(p.stem, light / f"{p.stem[7:]}.tif", points, weights) for p in sorted((KEPT / NAME).glob("kerala_*.npz"))]
        seen = [(n, v) for n, v in pool.map(space, jobs) if v]
    rms = lambda e: np.sqrt((e ** 2).mean()) if len(e) else np.nan
    print(f"{'':24}  Swiss  urban sparse  hilly forest worse/12 | Imphal | Kerala (ground, raised)")
    for r, v in rows.items():
        per = [np.mean([x for x, d in zip(v, data) if f"_{l}_" in d[0]]) for l in lands]
        worse = sum(x > n + .02 for x, n in zip(v, rows["now"]))
        im = [rms(e) for n, s in seen if n == "imphal" for e in s[r]]
        ke = [rms(np.concatenate([s[r][i] for n, s in seen if n != "imphal"])) for i in (0, 1)] if len(seen) > 1 else [np.nan] * 2
        print(f"{r:24}" + "".join(f"{x:7.2f}" for x in (np.mean(per), *per)) + f"{worse:6}   | {im[0]:.2f} {im[1]:.2f} | {ke[0]:.2f} {ke[1]:.2f}   "
              + (" ".join(f"{p}={w:.2f}" for p, w in zip(RECIPES[r], weights[r])) if r in weights else ""))
