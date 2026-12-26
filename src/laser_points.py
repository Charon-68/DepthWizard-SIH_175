"""
Heights measured by the laser of NASA's satellite ICESat-2 (product ATL03, from OpenAltimetry).

The satellite draws lines of single points over the whole world, so also where no open laser map
was found, as in India. A point is one returned photon. Its spot on the ground is about 11 m wide
and may lie a few metres off, so single points are not compared. They are joined to pieces along
the line, and only pieces in which the points agree are used: open ground, a large roof or a closed
crown. Between palms most points come back from the ground, though the surface is the crowns. So a
piece is left out when more weak points lie above it than the even noise of daylight explains.
This choice looks at the laser alone and never at the heights that are being tested.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.transform import array_bounds
from rasterio.warp import transform as change_coordinates
from rasterio.warp import transform_bounds

from src.datum import shift
from src.photo import Photo

SURE = ("Medium", "High")  # how sure the makers are that a photon came back from the surface
PIECE = 10.0  # metres along the line
FEWEST = 5  # points in a piece
AGREE = 1.0  # metres between the lowest and the highest tenth of a piece
AROUND = 100.0  # metres to both sides in which the ground is looked for
RAISED = 2.5  # metres above that ground: a roof or a crown
CROWNS = (2.5, 30.0)  # metres above a piece in which weak points are counted
BESIDE = 15.0  # metres to both sides of the middle of a piece, for the same


@dataclass
class Piece:
    height: float  # metres above EGM2008
    raised: bool
    rows: np.ndarray
    columns: np.ndarray


def read_beams(path: Path) -> list[np.ndarray]:
    """For each beam: longitude, latitude, metres above the WGS 84 ellipsoid, 1 if sure."""
    beams = []
    for beam in json.loads(Path(path).read_text("utf-8")):
        parts = [np.insert(np.asarray(part["data"], float), 3, part["name"] in SURE, axis=1)
                 for part in beam["series"] if part["data"]]
        if parts:
            points = np.concatenate(parts)
            beams.append(points[np.argsort(points[:, 0])][:, [1, 0, 2, 3]])
    return beams


def _crowns_above(height: float, near: np.ndarray, beside: np.ndarray) -> bool:
    """`near` holds the heights of all weak points around, `beside` of those next to the piece."""
    below, low, high = height - CROWNS[0], height + CROWNS[0], height + CROWNS[1]
    count = ((beside > low) & (beside < high)).sum()
    # The noise is as dense above and below the ground as between the crowns.
    empty = near[(near < below) | (near > high)]
    span = max(near.max(initial=high) - high, 0) + max(below - near.min(initial=below), 0)
    expected = len(empty) / span * (high - low) * BESIDE / AROUND if span else 0
    return count > 1 + expected + 2 * math.sqrt(expected)


def pieces(beams: list[np.ndarray], photo: Photo) -> list[Piece]:
    """The usable pieces inside the photo, each beam from north to south."""
    found = []
    height, width = photo.valid.shape
    west, south, east, north = transform_bounds(
        photo.crs, "EPSG:4326", *array_bounds(height, width, photo.transform))
    for beam in beams:
        # A quick look first: a beam has many points of noise, and turning them all takes long.
        close = ((beam[:, 0] >= west) & (beam[:, 0] <= east)
                 & (beam[:, 1] >= south) & (beam[:, 1] <= north))
        if not close.any():
            continue
        lon, lat, up, sure = beam[close][::-1].T
        x, y = change_coordinates("EPSG:4326", photo.crs, lon, lat)
        columns, rows = ~photo.transform @ (np.asarray(x), np.asarray(y))
        rows, columns = np.floor(rows).astype(int), np.floor(columns).astype(int)
        inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        inside[inside] = photo.valid[rows[inside], columns[inside]]
        if not inside.any():
            continue
        rows, columns = rows[inside], columns[inside]
        up = (up + shift("wgs84", "egm2008", lon, lat))[inside]
        sure = sure[inside] > 0
        # Metres along the line. The satellite flies nearly north to south.
        along = np.hypot((rows - rows[0]) * photo.pixel[0], (columns - columns[0]) * photo.pixel[1])
        number = (along // PIECE).astype(int)
        for one in np.unique(number[sure]):
            here = sure & (number == one)
            low, high = np.percentile(up[here], (10, 90))
            if here.sum() < FEWEST or high - low > AGREE:
                continue
            middle = float(np.median(up[here]))
            away = np.abs(along - along[here].mean())
            if _crowns_above(middle, up[~sure & (away <= AROUND)], up[~sure & (away <= BESIDE)]):
                continue
            ground = np.percentile(up[sure & (away <= AROUND)], 5)
            found.append(Piece(middle, bool(middle - ground > RAISED), rows[here], columns[here]))
    return found


def sample(surface: np.ndarray, found: list[Piece]) -> np.ndarray:
    """The middle height of a surface at the points of each piece. NaN where it has a gap."""
    return np.array([np.median(surface[piece.rows, piece.columns]) for piece in found])
