"""
Move heights from one zero level to another, without internet.

A height needs a zero level (a vertical datum). SRTM counts from the EGM96 geoid, Copernicus GLO-30
from the EGM2008 geoid and CartoDEM from the WGS 84 ellipsoid. A geoid is a model of mean sea level,
the ellipsoid is a smooth ball that GPS uses. In southern India the sea lies about 100 m below the
ellipsoid, so the same hill is 100 m lower in a file that counts from the ellipsoid.

geoid.tif holds both geoids, thinned from the official grids by scripts/make_geoid.py. The error
that remains, measured on land at every point of a finer grid (EGM2008 every 2.5 arc-minutes from
NGA, EGM96 every 5 from GeographicLib):

    EGM2008, India           at most 0.13 m, RMS 0.01 m (0.22 m in the Himalaya beyond the border)
    EGM2008, the world       at most 1.7 m on steep islands, RMS 0.05 m
    EGM96, India             at most 0.16 m, RMS 0.01 m
    EGM96, the world         at most 0.17 m, RMS 0.01 m

Other programs may draw straight lines between the 15-minute points of EGM96, as PROJ and GDAL do.
In India they then differ from this file by a few centimetres, and by 0.9 m at worst.
"""

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
from rasterio._err import CPLE_BaseError
from rasterio.crs import CRS
from rasterio.errors import RasterioError
from rasterio.warp import transform as change_coordinates

from src.photo import ground_pixel

# Written to follow "metres above".
DATUMS = {"egm2008": "the EGM2008 geoid (about mean sea level)",  # EPSG:3855
          "egm96": "the EGM96 geoid (about mean sea level)",  # EPSG:5773
          "wgs84": "the WGS 84 ellipsoid (as GPS counts, not sea level)"}  # EPSG:4979
CODES = {"egm2008": "EPSG:3855", "egm96": "EPSG:5773", "wgs84": "EPSG:4979"}
FILE = Path(__file__).with_name("geoid.tif")
SPARE = 3  # cells repeated around the world, so that no place is at an edge
LATTICE = 1000.0  # metres between the points computed for a raster. The geoid is smooth
MOST_POINTS = 1000  # along each side of that lattice, which bounds memory for a whole continent
SPELLINGS = {"egm2008": r"EGM ?(20)?08", "egm96": r"EGM ?(19)?96",
             "wgs84": r"WGS ?(19)?84|World Geodetic System 1984"}


class DatumError(ValueError):
    """
    The zero level cannot be used. The message is written for the person who chose the file.
    `name` is set when the file names a zero level that is fine in itself but cannot be converted.
    """

    def __init__(self, message: str, name: str = ""):
        super().__init__(message)
        self.name = name


@dataclass(frozen=True)
class _Grid:
    """Heights of a geoid above the ellipsoid at regular steps of longitude and latitude."""

    heights: np.ndarray  # [rows from the north, columns from the west] in metres
    west: float  # degrees at the first column
    north: float  # degrees at the first row
    step: float  # degrees

    def covers(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Are there two points of the grid on every side?"""
        rows, columns = self.heights.shape
        down, across = (self.north - lat) / self.step, (lon - self.west) / self.step
        return (down >= 1) & (down < rows - 2) & (across >= 1) & (across < columns - 2)

    def at(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """A smooth curve through the nearest 4 x 4 points. Straight lines are 2 to 5 times worse"""
        down, across = (self.north - lat) / self.step, (lon - self.west) / self.step
        row, column = np.floor(down).astype(int), np.floor(across).astype(int)
        result = np.zeros(lon.shape)
        for i, high in enumerate(_shares(down - row), -1):
            for j, wide in enumerate(_shares(across - column), -1):
                result += high * wide * self.heights[row + i, column + j]
        return result


def _shares(t: np.ndarray) -> tuple[np.ndarray, ...]:
    """What four neighbours add at the part `t` of the way from the second to the third."""
    return ((-t ** 3 + 2 * t ** 2 - t) / 2, (3 * t ** 3 - 5 * t ** 2 + 2) / 2,
            (-3 * t ** 3 + 4 * t ** 2 + t) / 2, (t ** 3 - t ** 2) / 2)


def _around_the_world(heights: np.ndarray) -> np.ndarray:
    """Repeat some cells past the date line, and past each pole those of the opposite longitude."""
    opposite = np.roll(heights, heights.shape[1] // 2, 1)
    heights = np.concatenate([opposite[SPARE:0:-1], heights, opposite[-2:-2 - SPARE:-1]])
    return np.pad(heights, ((0, 0), (SPARE, SPARE)), mode="wrap")


@lru_cache(maxsize=1)
def _grids() -> dict[str, list[_Grid]]:
    """The grids of each geoid, the coarse one of the whole world first."""
    found = {}
    with rasterio.open(FILE) as file:
        pages = file.subdatasets
    for page in pages:
        with rasterio.open(page) as file:
            step, heights = file.transform.a, file.read().astype(np.float32) * file.scales[0]
            west, north = file.transform @ (0.5, 0.5)
            names = [text.split()[0].lower() for text in file.descriptions]
        for name, band in zip(names, heights, strict=True):
            spare = 0 if name in found else SPARE
            grid = _Grid(_around_the_world(band) if spare else band, west - spare * step,
                         north + spare * step, step)
            found.setdefault(name, []).append(grid)
    return found


def _check(datum: str) -> None:
    if datum not in DATUMS:
        raise DatumError(f"unknown zero level {datum!r}. Choose one of {', '.join(DATUMS)}")


def geoid(datum: str, lon, lat) -> np.ndarray:
    """
    Metres from the WGS 84 ellipsoid up to the zero level, so negative where that is below it.

    Longitudes may count from -180 to 180 or from 0 to 360. NaN for a place that is not on Earth.
    """
    _check(datum)
    lon, lat = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float))
    known = np.isfinite(lon) & (np.abs(lat) <= 90)
    result = np.where(known, 0.0, np.nan)
    if datum == "wgs84":
        return result
    lon, lat = (np.where(known, lon, 0) + 180) % 360 - 180, np.where(known, lat, 0)
    world, *finer = _grids()[datum]
    result += world.at(lon, lat)
    for grid in finer:
        inside = grid.covers(lon, lat) & known
        result[inside] = grid.at(lon[inside], lat[inside])
    return result


def shift(start: str, end: str, lon, lat) -> np.ndarray:
    """ADD this to heights that count from `start` to get heights that count from `end`."""
    return geoid(start, lon, lat) - geoid(end, lon, lat)


def _stretch(values: np.ndarray, length: int) -> np.ndarray:
    """More rows, on straight lines between the given ones. The first and last stay in place."""
    place = np.linspace(0, len(values) - 1, length)
    above = np.minimum(place.astype(int), max(len(values) - 2, 0))
    below = np.minimum(above + 1, len(values) - 1)
    share = (place - above).astype(np.float32)[:, None]
    return values[above] * (1 - share) + values[below] * share


def shift_on_grid(start: str, end: str, crs, transform, shape) -> np.ndarray:
    """
    `shift` for every pixel of a raster, float32 [H, W].

    It is computed at points about 1 km apart and drawn out between them, which changes it by less
    than 1 cm. A raster wider than 1000 km gets points further apart (0.2 m error at 3000 km).
    """
    if not crs:
        raise DatumError("the file has no coordinates, so its zero level cannot be changed")
    try:
        pixel = ground_pixel(crs, transform, shape)
        points = [min(side, MOST_POINTS, math.ceil((side - 1) * size / LATTICE) + 1)
                  for side, size in zip(shape, pixel, strict=True)]
        rows, columns = (np.linspace(0.5, side - 0.5, count)
                         for side, count in zip(shape, points, strict=True))
        columns, rows = np.meshgrid(columns, rows)
        x, y = transform @ (columns.ravel(), rows.ravel())
        lon, lat = change_coordinates(crs, "EPSG:4326", x, y)
    except (RasterioError, CPLE_BaseError, ValueError, ArithmeticError) as error:
        raise DatumError(f"the coordinates in the file cannot be used ({error})") from error
    coarse = shift(start, end, lon, lat).reshape(points).astype(np.float32)
    return _stretch(_stretch(coarse, shape[0]).T, shape[1]).T


def datum_of(crs) -> str | None:
    """
    The zero level that a coordinate system names, as a key of DATUMS.

    None when it names none, as in most files: then ask, or go by the product. Any other zero level
    (LN02, NGF-IGN69, EGM84) and heights in feet raise DatumError, whose message names them. Leave
    such heights as they are and show the message.
    """
    if not crs:
        return None
    system = CRS.from_user_input(crs).to_dict(projjson=True)
    system = system.get("source_crs", system)  # inside a description of a conversion
    for part in system.get("components", [system]):
        part = part.get("source_crs", part)
        upward = [axis for axis in part["coordinate_system"]["axis"]
                  if axis["direction"] in ("up", "down")]
        if not upward:
            continue
        base = part.get("base_crs", part)
        levels = base.get("datum") or base.get("datum_ensemble") or {}
        name = " / ".join(dict.fromkeys(filter(None, (part.get("name"), levels.get("name")))))
        unit = upward[0].get("unit", "metre")
        if unit != "metre" or upward[0]["direction"] == "down":
            unit = unit["name"] if isinstance(unit, dict) else unit
            raise DatumError(f'the file counts "{name}" {upward[0]["direction"]} in {unit}. Only '
                             "heights in metres can be used")
        for datum, spelling in SPELLINGS.items():
            if re.search(spelling, re.sub(r"[\s_-]+", " ", name), re.IGNORECASE):
                return datum
        raise DatumError(f'the file counts its heights from "{name}", which cannot be converted. '
                         "Known are EGM2008, EGM96 and the WGS 84 ellipsoid", name)
    return None
