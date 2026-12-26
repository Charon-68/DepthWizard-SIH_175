"""
Heights measured by the laser of NASA's satellite ICESat-2 (product ATL03, from OpenAltimetry).

The satellite draws lines of single points over the whole world, so also where no open laser map
was found, as in India. A point is one returned photon. Its spot on the ground is about 11 m wide
and may lie a few metres off, so single points are not compared. They are joined to pieces along
the line, and only pieces in which the points agree are used: open ground, a large roof or a closed
crown. This choice looks at the laser alone and never at the heights that are being tested.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio.warp import transform as change_coordinates

from src.datum import shift
from src.photo import Photo

SURE = ("Medium", "High")  # how sure the makers are that a photon came back from the surface
PIECE = 10.0  # metres along the line
FEWEST = 5  # points in a piece
AGREE = 1.0  # metres between the lowest and the highest tenth of a piece
AROUND = 100.0  # metres to both sides in which the ground is looked for
RAISED = 2.5  # metres above that ground: a roof or a crown


@dataclass
class Piece:
    height: float  # metres above EGM2008
    raised: bool
    rows: np.ndarray
    columns: np.ndarray


def read_beams(path: Path) -> list[np.ndarray]:
    """One array for each beam: longitude, latitude, metres above the WGS 84 ellipsoid."""
    beams = []
    for beam in json.loads(Path(path).read_text()):
        parts = [part["data"] for part in beam["series"] if part["name"] in SURE and part["data"]]
        if parts:
            points = np.concatenate([np.asarray(part, float) for part in parts])
            beams.append(points[np.argsort(points[:, 0])][:, [1, 0, 2]])
    return beams


def pieces(beams: list[np.ndarray], photo: Photo) -> list[Piece]:
    """The usable pieces inside the photo, each beam from north to south."""
    found = []
    height, width = photo.valid.shape
    for lon, lat, up in (beam[::-1].T for beam in beams):
        x, y = change_coordinates("EPSG:4326", photo.crs, lon, lat)
        columns, rows = ~photo.transform @ (np.asarray(x), np.asarray(y))
        rows, columns = np.floor(rows).astype(int), np.floor(columns).astype(int)
        inside = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        inside[inside] = photo.valid[rows[inside], columns[inside]]
        if not inside.any():
            continue
        rows, columns = rows[inside], columns[inside]
        up = (up + shift("wgs84", "egm2008", lon, lat))[inside]
        # Metres along the line. The satellite flies nearly north to south.
        along = np.hypot((rows - rows[0]) * photo.pixel[0], (columns - columns[0]) * photo.pixel[1])
        number = (along // PIECE).astype(int)
        for one in np.unique(number):
            here = number == one
            low, high = np.percentile(up[here], (10, 90))
            if here.sum() < FEWEST or high - low > AGREE:
                continue
            middle = float(np.median(up[here]))
            near = np.abs(along - along[here].mean()) <= AROUND
            ground = np.percentile(up[near], 5)
            found.append(Piece(middle, bool(middle - ground > RAISED), rows[here], columns[here]))
    return found


def sample(surface: np.ndarray, found: list[Piece]) -> np.ndarray:
    """The middle height of a surface at the points of each piece. NaN where it has a gap."""
    return np.array([np.median(surface[piece.rows, piece.columns]) for piece in found])
