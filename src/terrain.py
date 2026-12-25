"""
From heights above ground to absolute surface heights, as in a digital surface model.

A free 30 m elevation model of the whole Earth already holds the hills and the blurred outline
of the buildings. What it lacks is the fine detail that the photo shows. So the large shapes come
from the elevation model and only the detail comes from the network. The network can then be wrong
about the ground level without moving the result.
"""

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from rasterio._err import CPLE_BaseError
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.fill import fillnodata
from rasterio.merge import merge
from rasterio.warp import reproject, transform_bounds
from rasterio.warp import transform as change_coordinates
from rasterio.windows import Window

from src.datum import CODES, DATUMS, DatumError, datum_of, shift_on_grid
from src.photo import Photo, ground_pixel, on_the_map, open_tiff

BLUR = 30.0  # metres: shapes wider than about this come from a global elevation model
FINE, GLOBAL = 4.0, 25.0  # metres: cells below which the photo adds nothing, and of global models
MOST_TILES = 9  # one-degree tiles around one photo. A photo of a whole country is not one
MOST_CELLS = 60_000_000  # of an elevation file around the photo, to fit in memory
FEET = {"ft": 0.3048, "foot": 0.3048, "feet": 0.3048, "us survey foot": 1200 / 3937,
        "us-ft": 1200 / 3937}
MOST_BYTES = 20_000_000  # of a table of points
SPREAD = 0.1  # share of the photo's side by which points must spread in every direction for a tilt
MISSING = -9999.0
PATIENCE = 10  # seconds to wait for a server that does not answer
MARGIN = 0.002  # degrees around the photo, about seven cells
COPERNICUS = "Copernicus GLO-30"
UNNAMED = "the zero level of the elevation file"
COPERNICUS_CREDIT = (
    "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS "
    "by the European Union and ESA; all rights reserved")


class TerrainError(ValueError):
    """The elevation data cannot be used. The message is written for the person who chose it."""


@dataclass
class Elevation:
    heights: np.ndarray  # [H, W] float32 in metres, NaN where nothing was measured
    crs: CRS
    transform: rasterio.Affine
    source: str
    datum: str = UNNAMED  # in words
    zero: str | None = None  # the same as a key of DATUMS, when it is one that can be converted

    def __post_init__(self):
        if self.zero:
            self.datum = DATUMS[self.zero]

    def counted_from(self, zero: str) -> "Elevation":
        """The same heights above another zero level."""
        if zero == self.zero:
            return self
        if self.zero is None:
            raise TerrainError(f"{self.source} does not say which zero level its heights count "
                               "from, so they cannot be converted. State it first")
        change = shift_on_grid(self.zero, zero, self.crs, self.transform, self.heights.shape)
        return replace(self, heights=self.heights + change, zero=zero)


def _bounds(photo: Photo, crs="EPSG:4326") -> tuple[float, float, float, float]:
    """Left, bottom, right and top of the photo, by default in degrees."""
    rows, columns = photo.valid.shape
    corners = [photo.transform @ p for p in ((0, 0), (columns, 0), (0, rows), (columns, rows))]
    xs, ys = zip(*corners, strict=True)
    return transform_bounds(photo.crs, crs, min(xs), min(ys), max(xs), max(ys))


def _window(file, photo: Photo) -> Window:
    """The cells around the photo and some more, for smooth slopes and holes at the edge."""
    left, bottom, right, top = _bounds(photo, on_the_map(file.crs))
    corners = [~file.transform @ p for p in ((left, top), (right, top), (left, bottom),
                                             (right, bottom))]
    columns, rows = zip(*corners, strict=True)
    first = [max(0, math.floor(min(v)) - 12) for v in (columns, rows)]
    last = [min(n, math.ceil(max(v)) + 12) for v, n in
            ((columns, file.width), (rows, file.height))]
    if first[0] >= last[0] or first[1] >= last[1]:
        raise TerrainError(f"{Path(file.name).name} does not cover the photo")
    return Window(*first, last[0] - first[0], last[1] - first[1])


def read_elevation(path: str | Path, zero: str | None = None,
                   around: Photo | None = None) -> Elevation:
    """
    An elevation model or reference heights from a GeoTIFF.

    zero     states the zero level (a key of DATUMS). Without it the file is asked. Most do not say
    around   read only the area of this photo, because models of a whole state do not fit in memory
    """
    try:
        with open_tiff(path) as file:
            if file.crs is None:
                raise TerrainError(f"{Path(path).name} has no coordinates, so its place is unknown")
            if file.count >= 3:
                raise TerrainError(f"{Path(path).name} looks like a photo: it has {file.count} "
                                   "bands. An elevation file has one, with heights")
            window = _window(file, around) if around is not None and around.crs else \
                Window(0, 0, file.width, file.height)
            if window.width * window.height > MOST_CELLS:
                raise TerrainError(f"{Path(path).name} is too large ({window.width:.0f} x "
                                   f"{window.height:.0f} cells). Cut out the area of the photo")
            heights = file.read(1, window=window, masked=True).astype(np.float32).filled(np.nan)
            heights = heights * file.scales[0] + file.offsets[0]
            heights *= FEET.get((file.units[0] or "").lower(), 1)
            transform, crs = file.window_transform(window), file.crs
    except (RasterioError, CPLE_BaseError) as error:
        raise TerrainError(f"{Path(path).name} cannot be read as a GeoTIFF") from error
    heights[(heights < -1000) | (heights > 9500)] = np.nan  # unmarked fill values
    if not np.isfinite(heights).any():
        raise TerrainError(f"{Path(path).name} holds no heights")
    found = Elevation(heights, on_the_map(crs), transform, Path(path).name)
    try:
        return replace(found, zero=zero or datum_of(crs))
    except DatumError as error:
        if not error.name:  # heights in feet, or counted downwards
            raise TerrainError(f"{Path(path).name}: {error}") from error
        return replace(found, datum=f"the zero level {error.name}")


def copernicus_address(name: str) -> str:
    return f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"


def _whole_cells(grid: rasterio.Affine, window) -> tuple[float, float, float, float]:
    """Widen a window to the cells of a grid. Otherwise a column goes missing between tiles."""
    west, south, east, north = window
    left, top = (math.floor(v + 1e-6) for v in ~grid @ (west, north))
    right, bottom = (math.ceil(v - 1e-6) for v in ~grid @ (east, south))
    (west, north), (east, south) = grid @ (left, top), grid @ (right, bottom)
    return west, south, east, north


def fetch_copernicus(photo: Photo, cache: Path) -> Elevation:
    """The part of the global elevation model around the photo. Kept, so it is fetched once."""
    west, south, east, north = _bounds(photo)
    window = (west - MARGIN, south - MARGIN, east + MARGIN, north + MARGIN)
    kept = Path(cache) / ("copernicus_" + "_".join(f"{v:.4f}" for v in window) + ".tif")
    if not kept.exists():
        names = [f"Copernicus_DSM_COG_10_{'N' if y >= 0 else 'S'}{abs(y):02d}_00_"
                 f"{'E' if x >= 0 else 'W'}{abs(x):03d}_00_DEM"
                 for y in range(math.floor(window[1]), math.floor(window[3]) + 1)
                 for x in range(math.floor(window[0]), math.floor(window[2]) + 1)]
        if len(names) > MOST_TILES:
            raise TerrainError("the photo covers too large an area to fetch its elevation. Give an "
                               "elevation file with --dem")
        files, sea = [], False
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60",
                          GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_MAX_RETRY="3"):
            try:
                for name in names:
                    try:
                        with rasterio.Env(GDAL_HTTP_MAX_RETRY="0", GDAL_HTTP_TIMEOUT=str(PATIENCE),
                                          GDAL_HTTP_CONNECTTIMEOUT=str(PATIENCE)):
                            files.append(rasterio.open(copernicus_address(name)))
                    except RasterioError as error:
                        if "HTTP response code: 404" not in str(error):  # never guess what is there
                            raise TerrainError(
                                "the global elevation model could not be reached. Check the "
                                "internet connection and try again, or give an elevation file with "
                                "--dem") from error
                        sea = True  # open sea has no tile
                if not files:
                    raise TerrainError("Copernicus has no elevation for this place. It is open "
                                       "sea, or a region that the model leaves out")
                data, transform = merge(files, bounds=_whole_cells(files[0].transform, window),
                                        nodata=MISSING, dtype="float32")
            except RasterioError as error:
                raise TerrainError("the download of the elevation model broke off. Try again, or "
                                   "give an elevation file with --dem") from error
            finally:
                for file in files:
                    file.close()
        if sea:
            data[data == MISSING] = 0
        kept.parent.mkdir(parents=True, exist_ok=True)
        unfinished = kept.with_suffix(".part")
        with rasterio.open(unfinished, "w", driver="GTiff", count=1, height=data.shape[1],
                           width=data.shape[2], dtype="float32", crs="EPSG:4326",
                           transform=transform, nodata=MISSING) as file:
            file.write(data)
        unfinished.replace(kept)
    found = read_elevation(kept, "egm2008")
    found.source = COPERNICUS
    return found


def is_coarse(elevation: Elevation, photo: Photo) -> bool:
    """Are its cells much larger than the pixels of the photo?"""
    cell = ground_pixel(elevation.crs, elevation.transform, elevation.heights.shape)
    return min(cell) > 2 * max(photo.pixel)


def on_photo_grid(elevation: Elevation, photo: Photo, fill: bool = True) -> np.ndarray:
    """
    Heights on the pixels of the photo: coarse ones as smooth slopes, fine ones as they are.

    `fill` closes small holes, which a surface needs. A reference keeps its holes, because nothing
    was measured there.
    """
    heights = elevation.heights
    if fill and not np.isfinite(heights).all():
        still = -1e6  # marks what is too far from any height
        heights = fillnodata(np.nan_to_num(heights, nan=still), np.isfinite(heights),
                             max_search_distance=10)
        heights = np.where(heights < still / 2, np.nan, heights)
    result = np.full(photo.valid.shape, np.nan, np.float32)
    reproject(heights, result, src_transform=elevation.transform, src_crs=elevation.crs,
              dst_transform=photo.transform, dst_crs=photo.crs, src_nodata=np.nan,
              dst_nodata=np.nan, resampling=Resampling.cubic
              if is_coarse(elevation, photo) else Resampling.bilinear)
    return result


def on_coarse_grid(heights: np.ndarray, photo: Photo, elevation: Elevation) -> np.ndarray:
    """The average of our heights in each cell of the elevation model. NaN unless it is full."""
    keep = np.isfinite(heights)
    layers = np.stack([np.where(keep, heights, 0), keep]).astype(np.float32)
    cells = np.zeros((2, *elevation.heights.shape), np.float32)
    reproject(layers, cells, src_transform=photo.transform, src_crs=photo.crs,
              dst_transform=elevation.transform, dst_crs=elevation.crs,
              resampling=Resampling.average)
    inside = np.zeros(elevation.heights.shape, np.float32)  # share of the cell the photo covers
    wide = np.pad(np.ones(heights.shape, np.float32), 200)
    reproject(wide, inside, src_transform=photo.transform @ rasterio.Affine.translation(-200, -200),
              src_crs=photo.crs, dst_transform=elevation.transform, dst_crs=elevation.crs,
              resampling=Resampling.average)
    full = (cells[1] > 0.95) & (inside > 0.95)
    return np.where(full, cells[0] / np.maximum(cells[1], 1e-6), np.nan)


def smooth(heights: np.ndarray, pixel: tuple[float, float], metres: float) -> np.ndarray:
    """Blur by a bell curve of this width. Missing pixels take no part."""
    keep = np.isfinite(heights)
    layers = torch.from_numpy(np.stack([np.where(keep, heights, 0), keep]).astype(np.float32))[None]
    shape = layers.shape[-2:]
    # A wide blur looks the same on a coarser grid, and is a hundred times faster there.
    size = [max(1, min(n, round(n * p / metres * 6))) for n, p in zip(shape, pixel, strict=True)]
    layers = F.interpolate(layers, size=size, mode="area")
    for axis in (0, 1):
        width = metres / (pixel[axis] * shape[axis] / size[axis])
        reach = max(1, math.ceil(3 * width))
        bell = torch.exp(-0.5 * (torch.arange(-reach, reach + 1) / width) ** 2)
        view = (1, 1, -1, 1) if axis == 0 else (1, 1, 1, -1)
        padding = (reach, 0) if axis == 0 else (0, reach)
        layers = F.conv2d(layers.transpose(0, 1), bell.view(view), padding=padding).transpose(0, 1)
    layers = F.interpolate(layers, size=shape, mode="bilinear")[0]
    return (layers[0] / layers[1].clamp(min=1e-6)).numpy()


def detail_width(cell: float) -> float | None:
    """
    The size in metres below which shapes are taken from the photo, for cells of this size.

    Whatever a cell shows must not be added again, or buildings count twice. Global models from
    radar are smoother than their cells. All of this was compared on validation scenes.
    """
    if cell < FINE:
        return None
    return cell / 2 if cell < GLOBAL else max(BLUR, cell)


def absolute_heights(photo: Photo, above_ground: np.ndarray, elevation: Elevation,
                     blur: float | None = None) -> np.ndarray:
    """Surface heights in metres above the zero level of the elevation model."""
    base = on_photo_grid(elevation, photo)
    if np.isfinite(base[photo.valid]).mean() < 0.98:
        raise TerrainError(f"{elevation.source} does not cover the photo")
    width = blur or detail_width(max(ground_pixel(elevation.crs, elevation.transform,
                                                  elevation.heights.shape)))
    if width is None:
        return base
    above_ground = np.where(photo.valid, above_ground, np.nan)
    detail = above_ground - smooth(above_ground, photo.pixel, width)
    return (base + detail).astype(np.float32)


def read_points(path: str | Path, photo: Photo) -> list[tuple[float, float, float]]:
    """Measured heights from a table with the columns x,y,height or lon,lat,height."""
    if Path(path).stat().st_size > MOST_BYTES:
        raise TerrainError(f"{Path(path).name} is too large for a table of measured points")
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:
            rows = [{(k or "").strip().lower(): v for k, v in row.items()}
                    for row in csv.DictReader(file)]
        if rows and "lon" in rows[0]:
            lon, lat = ([float(row[k]) for row in rows] for k in ("lon", "lat"))
            xs, ys = change_coordinates("EPSG:4326", photo.crs, lon, lat)
        else:
            xs, ys = ([float(row[k]) for row in rows] for k in ("x", "y"))
        heights = [float(row["height"]) for row in rows]
        if not np.isfinite([*xs, *ys, *heights]).all():
            raise ValueError("not a number")
    except (KeyError, TypeError, AttributeError, ValueError, csv.Error) as error:
        raise TerrainError(f"{Path(path).name} needs the columns x,y,height or lon,lat,height "
                           "with one number in each") from error
    if not rows:
        raise TerrainError(f"{Path(path).name} has no points")
    return list(zip(xs, ys, heights, strict=True))


def adjust_to_points(photo: Photo, heights: np.ndarray, points) -> tuple[np.ndarray, str]:
    """Move the surface onto measured points, and tilt it when there are enough of them."""
    rows, columns = heights.shape
    placed = []
    for x, y, measured in points:
        column, row = (math.floor(v) for v in ~photo.transform @ (x, y))
        if 0 <= row < rows and 0 <= column < columns and np.isfinite(heights[row, column]):
            placed.append((row / rows - 0.5, column / columns - 0.5,
                           measured - heights[row, column]))
    if not placed:
        raise TerrainError("none of the points lies inside the photo")
    down, across, error = np.array(placed).T
    tilt = np.array([np.median(error), 0.0, 0.0])
    narrow = len(placed) < 2 or \
        np.linalg.eigvalsh(np.cov([down, across]))[0] ** 0.5 < SPREAD  # in their closest direction
    if len(placed) >= 6 and not narrow:  # a plane. Points that disagree with the rest get less say
        table = np.stack([np.ones_like(down), down, across], 1)
        for _ in range(20):
            off = np.abs(error - table @ tilt)
            say = 1 / np.maximum(off, max(0.5, np.median(off)))
            tilt = np.linalg.lstsq(table * say[:, None] ** 0.5, error * say ** 0.5, rcond=None)[0]
    plane = (tilt[0] + tilt[1] * (np.arange(rows) / rows - 0.5)[:, None]
             + tilt[2] * (np.arange(columns) / columns - 0.5)[None])
    left = np.median(np.abs(error - tilt[0] - tilt[1] * down - tilt[2] * across))
    note = (f"moved by {tilt[0]:+.1f} m to fit {len(placed)} points; "
            f"half of them now agree within {left:.1f} m")
    if len(placed) >= 6 and narrow:
        note += ". They lie in a line or close together, so the surface was not tilted"
    return (heights + plane).astype(np.float32), note


def write_geotiff(path: Path, heights: np.ndarray, photo: Photo, what: str, datum: str,
                  unit: str | None = "metre", zero: str | None = None) -> None:
    """
    32-bit heights, with the photo's coordinates when it has any.

    The zero level is written as tags. As a part of the coordinate system it would make some
    programs shift the heights a second time.
    """
    place = {"crs": photo.crs, "transform": photo.transform} if photo.crs else {}
    with rasterio.open(path, "w", driver="GTiff", count=1, height=heights.shape[0],
                       width=heights.shape[1], dtype="float32", nodata=MISSING, compress="deflate",
                       predictor=3, tiled=True, bigtiff="if_safer", **place) as file:
        file.write(np.nan_to_num(heights, nan=MISSING).astype(np.float32), 1)
        if unit:
            file.units = (unit,)
        file.set_band_description(1, what)
        if zero:
            name = "ellipsoid" if zero == "wgs84" else "geoid"
            short = {"wgs84": "WGS 84"}.get(zero, zero.upper())
            file.update_tags(vertical_datum=f"{short} {name}, {CODES[zero]}")
        file.update_tags(heights=f"metres above {datum}" if datum else what,
                         made_by="DepthWizard: estimated from one photo, not measured")
