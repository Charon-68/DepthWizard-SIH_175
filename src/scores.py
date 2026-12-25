"""
Height errors in metres, kept per tile so that any group of tiles can be scored later.

Every number is pooled over pixels. The uncertainty comes from resampling whole tiles, because
the million pixels of one tile are not independent: they show the same few streets.
"""

import numpy as np

# GAMUS class ids: 0 other, 1 ground, 2 low vegetation, 3 building, 4 water, 5 road, 6 tree
CLASSES = {"buildings": 3, "trees": 6, "ground and road": (1, 2, 5)}
HEIGHTS = {  # by true height: tall things are rare, so the overall error hides them
    "under 3 m": (-np.inf, 3),
    "3 to 10 m": (3, 10),
    "10 to 20 m": (10, 20),
    "20 m and taller": (20, np.inf),
}
GROUPS = ("all", *CLASSES, *HEIGHTS)
METRICS = ("MAE", "RMSE", "bias", "correlation")


def _sums(guess, height) -> list[float]:
    guess, height = guess.astype(np.float64), height.astype(np.float64)
    error = guess - height
    return [error.size, np.abs(error).sum(), np.square(error).sum(), guess.sum(), height.sum(),
            np.square(guess).sum(), np.square(height).sum(), (guess * height).sum()]


def _metric(name: str, sums: np.ndarray) -> np.ndarray:
    """`sums` ends in the eight values of `_sums`. Empty groups become NaN."""
    count, absolute, squared, g, h, gg, hh, gh = np.moveaxis(sums, -1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "MAE":
            return absolute / count
        if name == "RMSE":
            return np.sqrt(squared / count)
        if name == "bias":  # above zero: guessed too tall
            return (g - h) / count
        spread = (gg - g * g / count) * (hh - h * h / count)
        return (gh - g * h / count) / np.sqrt(np.maximum(spread, 0))


class TileScores:
    def __init__(self):
        self.tiles: dict[str, np.ndarray] = {}  # tile -> group x sums

    def add(self, tile: str, guess, height, mask, classes=None) -> None:
        guess, height, mask = (np.asarray(x).squeeze() for x in (guess, height, mask))
        rows = [_sums(guess[mask], height[mask])]
        for ids in CLASSES.values():
            keep = mask & np.isin(np.asarray(classes).squeeze(), ids) if classes is not None \
                else np.zeros_like(mask)
            rows.append(_sums(guess[keep], height[keep]))
        for low, high in HEIGHTS.values():
            keep = mask & (height >= low) & (height < high)
            rows.append(_sums(guess[keep], height[keep]))
        self.tiles[tile] = np.array(rows)

    def places(self) -> list[str]:
        """The part of the tile names before the first underscore: the cities."""
        return sorted({tile.split("_")[0] for tile in self.tiles})

    def _table(self, place: str | None) -> np.ndarray:
        names = sorted(t for t in self.tiles if place in (None, t.split("_")[0]))
        return np.stack([self.tiles[name] for name in names])

    def summary(self, place: str | None = None) -> dict[str, dict[str, float | None]]:
        total = self._table(place).sum(0)
        return {
            group: {
                metric: float(value) if np.isfinite(value := _metric(metric, total[i])) else None
                for metric in METRICS
            } | {"pixels": int(total[i, 0])}
            for i, group in enumerate(GROUPS)
        }

    def within(self, metric: str, place: str | None = None) -> float | None:
        """The metric of each tile alone, averaged. For correlation: a valley and a mountain in one
        pool always correlate, however bad the heights inside each of them are."""
        values = _metric(metric, self._table(place)[:, 0])
        return float(np.nanmean(values)) if np.isfinite(values).any() else None

    def resampled(self, metric: str, group="all", place=None, rounds=2000, seed=0) -> np.ndarray:
        """The metric for many random redraws of the tiles, each city redrawn on its own."""
        rng, total = np.random.default_rng(seed), 0
        for city in [place] if place else self.places():
            table = self._table(city)[:, GROUPS.index(group)]
            total = total + table[rng.integers(0, len(table), (rounds, len(table)))].sum(1)
        return _metric(metric, total)

    def interval(self, metric: str, group="all", place=None) -> tuple[float, float]:
        """The range that holds 95% of the redraws."""
        low, high = np.nanpercentile(self.resampled(metric, group, place), (2.5, 97.5))
        return float(low), float(high)

    def to_json(self) -> dict:
        return {"groups": GROUPS, "tiles": {t: rows.tolist() for t, rows in self.tiles.items()}}

    @classmethod
    def from_json(cls, saved: dict) -> "TileScores":
        if tuple(saved["groups"]) != GROUPS:
            raise ValueError("these scores were saved with other groups. Score the model again")
        scores = cls()
        scores.tiles = {tile: np.array(rows) for tile, rows in saved["tiles"].items()}
        return scores


def compare(old: TileScores, new: TileScores, metric: str, group="all", place=None) -> dict:
    """New minus old on the same tiles, with the range that holds 95% of the redraws."""
    if old.tiles.keys() != new.tiles.keys():
        raise ValueError("only scores on the same tiles can be compared")
    # The same seed redraws the same tiles for both, so tiles that are hard for both cancel out.
    change = new.resampled(metric, group, place) - old.resampled(metric, group, place)
    low, high = np.nanpercentile(change, (2.5, 97.5))
    before, after = (s.summary(place)[group][metric] for s in (old, new))
    difference = None if None in (before, after) else after - before
    return {"old": before, "new": after, "difference": difference,
            "low": float(low), "high": float(high)}
