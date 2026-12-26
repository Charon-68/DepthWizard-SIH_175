"""
A list of the buildings in a photo, for map programs (GeoJSON) and tables (CSV).

The network gives heights and does not say what stands there. A tree is as high as a house, so a
raised place only counts as a building when it also looks like one: roofs are brighter, less
coloured and rougher over a few metres than crowns. `scripts/evaluate_buildings.py` fitted that
rule on training tiles and measures how often it is right. Houses that touch become one entry.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rasterio import features
from rasterio.transform import Affine
from rasterio.warp import transform, transform_geom

from src.crops import resample
from src.photo import Photo

CELL = 0.5  # metres: the size of the cells in which roofs are looked for
COARSEST = 1.0  # metres per pixel: beyond this the outline of a house cannot be trusted
RAISED = 2.5  # metres above ground
LEAST = 80  # cells, 20 square metres
SMOOTH = 7  # cells: single cells follow their neighbours
LIKELY = -1.0  # score from which a cell may belong to a roof. Above 0 it is a roof
SURE = 0.4  # share of a piece that must score above 0
# What `scripts/evaluate_buildings.py --fit` prints.
WEIGHTS = (8.146, 12.084, -10.608, -6.835, 2.97, 1.897, 7.343, -0.618,
           -46.654, 0.76, 76.184, 0.622, 0.418, 1.045, 11.141)


@dataclass
class Building:
    height: float  # metres above ground, the middle one of all its heights
    area: float  # square metres
    x: float  # the middle, in the photo's coordinates or, without any, in pixels
    y: float
    outline: list[list[tuple[float, float]]]  # the outer ring, then courtyards
    cut: bool  # goes on beyond the edge of the photo
    ground: float | None = None  # absolute heights, when the photo has them
    top: float | None = None
    error: float | None = None  # how wrong the height probably is


def looks(image: torch.Tensor) -> torch.Tensor:
    """What the rule looks at, for a [3, H, W] photo from 0 to 1 with pixels of CELL metres."""
    def average(x, size):
        return F.avg_pool2d(x[None], size, 1, size // 2, count_include_pad=False)[0]

    def rough(size):
        return ((average(grey * grey, size) - average(grey, size) ** 2).clamp(min=0).sqrt()
                + 0.01).log()[0]

    grey = image.mean(0, keepdim=True)
    red, green, blue = colour = average(image, 5)
    total, most, least = colour.sum(0) + 0.05, colour.amax(0), colour.amin(0)
    found = torch.stack([total / 3, (most - least) / (most + 0.05),
                         (2 * green - red - blue) / total, (red - blue) / total,
                         rough(5), rough(15), rough(31)])
    return torch.cat([found, found * found, torch.ones_like(found[:1])])


def roofs(image: torch.Tensor, above: torch.Tensor) -> np.ndarray:
    """True on the cells of buildings. The heights are [H, W], NaN where the photo is empty."""
    score = torch.tensordot(torch.tensor(WEIGHTS, dtype=torch.float32), looks(image), 1)[None, None]
    score = F.avg_pool2d(score, SMOOTH, 1, SMOOTH // 2, count_include_pad=False)[0, 0]
    raised = above > RAISED
    _, number = pieces((raised & (score > LIKELY)).numpy())
    size, sure = (np.bincount(number.ravel(), weights, number.max() + 1)
                  for weights in (None, (score > 0).numpy().ravel()))
    keep = sure >= SURE * size
    keep[0] = False
    # Fills small holes and drops specks smaller than a building.
    found = features.sieve(keep[number].astype(np.uint8), LEAST, connectivity=4) == 1
    return found & np.isfinite(above.numpy())


def pieces(found: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """The outline of every connected piece in cells, and the number of the piece on each cell."""
    shapes = [shape for shape, _ in features.shapes(found.astype(np.uint8), found, 4)]
    if not shapes:
        return [], np.zeros(found.shape, np.int32)
    return shapes, features.rasterize([(shape, i) for i, shape in enumerate(shapes, 1)],
                                      found.shape, dtype="int32")


def find_buildings(photo: Photo, above: np.ndarray, surface: np.ndarray | None = None,
                   spread: np.ndarray | None = None) -> list[Building]:
    """
    From the top of the photo to the bottom.

    above     height above ground in metres
    surface   absolute heights of the same pixels
    spread    how wrong each height probably is
    """
    if photo.pixel is None or max(photo.pixel) > COARSEST or not photo.valid.any():
        return []
    size = tuple(max(1, round(n * side / CELL))
                 for n, side in zip(above.shape, photo.pixel, strict=True))

    def on_cells(values):
        known = torch.from_numpy(np.isfinite(values) & photo.valid)[None].float()
        values = torch.from_numpy(np.nan_to_num(values).astype(np.float32))[None]
        share = resample(known, size)[0]
        return torch.where(share > 0.5, resample(values * known, size)[0] / share, torch.nan)

    # An empty border takes the average colour, as it does for the network.
    rgb = np.where(photo.valid[..., None], photo.rgb, photo.rgb[photo.valid].mean(0))
    image = resample(torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1), size)
    heights = on_cells(above)
    shapes, number = pieces(roofs(image, heights))

    seen = np.pad(np.isfinite(heights.numpy()), 1)
    inside = seen[1:-1, 1:-1] & seen[:-2, 1:-1] & seen[2:, 1:-1] & seen[1:-1, :-2] & seen[1:-1, 2:]
    layers = {"height": heights.numpy()}
    if surface is not None:
        layers["top"] = on_cells(surface).numpy()
        layers["ground"] = layers["top"] - layers["height"]
    if spread is not None:
        layers["error"] = on_cells(spread).numpy()
    side = above.shape[0] / size[0], above.shape[1] / size[1]  # pixels per cell
    place = (photo.transform if photo.crs else Affine.identity()) @ Affine.scale(side[1], side[0])
    cell = side[0] * photo.pixel[0] * side[1] * photo.pixel[1]

    order = np.argsort(number, axis=None, kind="stable")  # the cells of each piece, in a row
    ends = np.cumsum(np.bincount(number.ravel(), minlength=len(shapes) + 1))
    found = []
    for i, shape in enumerate(shapes):
        cells = np.unravel_index(order[ends[i]:ends[i + 1]], number.shape)
        middle = cells[0].mean() + 0.5, cells[1].mean() + 0.5
        x, y = place * middle[::-1]
        found.append((middle, Building(
            area=len(cells[0]) * cell, x=x, y=y, cut=not inside[cells].all(),
            outline=[[place * point for point in ring] for ring in shape["coordinates"]],
            **{name: float(np.nanmedian(layer[cells])) for name, layer in layers.items()})))
    return [building for _, building in sorted(found, key=lambda pair: pair[0])]


def _row(number: int, building: Building, counts_from: str) -> dict:
    row = {"number": number, "height_m": round(building.height, 1),
           "area_m2": round(building.area)}
    if building.top is not None:
        row |= {"ground_level_m": round(building.ground, 1), "top_level_m": round(building.top, 1),
                "levels_count_from": counts_from}
    if building.error is not None:
        row["probable_error_m"] = round(building.error, 1)
    return row | {"cut_by_edge": "yes" if building.cut else "no"}


def _against_the_clock(ring: list, wanted: bool) -> list:
    twice = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:], strict=False))
    return ring if (twice > 0) == wanted else ring[::-1]


def write_buildings(buildings: list[Building], photo: Photo, folder: Path,
                    counts_from: str = "") -> dict[str, Path]:
    """A table, and a map when the photo has a place. Returns the files by name."""
    rows = [_row(i, building, counts_from) for i, building in enumerate(buildings, 1)]
    files = {}
    if photo.crs:
        files["buildings_map"] = folder / "buildings.geojson"
        shapes = []
        for row, building in zip(rows, buildings, strict=True):
            shape = transform_geom(photo.crs, "EPSG:4326",
                                   {"type": "Polygon", "coordinates": building.outline},
                                   precision=7)
            rings = [_against_the_clock(ring, wanted=i == 0)
                     for i, ring in enumerate(shape["coordinates"])]
            shapes.append({"type": "Feature", "properties": row,
                           "geometry": {"type": "Polygon", "coordinates": rings}})
        files["buildings_map"].write_text(
            json.dumps({"type": "FeatureCollection", "features": shapes}), "utf-8")
    places = np.array([(b.x, b.y) for b in buildings]).reshape(-1, 2)
    names, digits = ("pixel_across", "pixel_down"), 0
    if photo.crs:
        names, digits = ("longitude", "latitude"), 6
        places = np.array(transform(photo.crs, "EPSG:4326", *places.T)).T
    for row, place in zip(rows, places, strict=True):
        row |= {name: round(float(part), digits)
                for name, part in zip(names, place, strict=True)}
    files["buildings_table"] = folder / "buildings.csv"
    # The mark at the start tells Excel that the file is UTF-8.
    with open(files["buildings_table"], "w", encoding="utf-8-sig", newline="") as file:
        table = csv.DictWriter(file, rows[0] if rows else ["number", "height_m", "area_m2"])
        table.writeheader()
        table.writerows(rows)
    return files
