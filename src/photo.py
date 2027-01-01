"""
Read any overhead photo: PNG, JPG, TIFF, GeoTIFF, 8 or 16 bit, grey, transparent or turned.

A photo file from a stranger is not trusted. Sizes are checked before pixels are unpacked, and
TIFF files are opened as TIFF only, because the library also knows formats that are really
instructions to open other files or web addresses.
"""

import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageOps, UnidentifiedImageError
from rasterio._err import CPLE_BaseError
from rasterio.crs import CRS
from rasterio.enums import ColorInterp, Resampling
from rasterio.errors import NotGeoreferencedWarning, RasterioError, RasterioIOError
from rasterio.warp import transform as change_coordinates

MOST_PIXELS = 25_000_000  # larger photos are read smaller: this bounds memory and waiting time
PILLOW_LIMIT = 150_000_000  # Pillow has to unpack the whole picture first
PICTURES = ("PNG", "JPEG", "WEBP", "BMP")  # and not EPS, which runs another program
SMALLEST_SIDE = 32
SCALE_RANGE = (0.02, 100)  # metres per pixel that make sense for a photo from above


class PhotoError(ValueError):
    """The photo cannot be used. The message is written for the person who chose it."""


@dataclass
class Photo:
    rgb: np.ndarray  # [H, W, 3] uint8
    valid: np.ndarray  # [H, W] bool, False where the file has no picture
    pixel: tuple[float, float] | None = None  # metres on the ground, down and across
    crs: CRS | None = None
    transform: rasterio.Affine | None = None  # pixel to map coordinates, with crs
    notes: list[str] = field(default_factory=list)  # what was changed on the way in


def on_the_map(crs: CRS) -> CRS:
    """A coordinate system without its vertical part, which GDAL would try to apply by itself."""
    system = crs.to_dict(projjson=True)
    if "components" in system:
        return CRS.from_string(json.dumps(system["components"][0]))
    if crs.is_geographic and len(system["coordinate_system"]["axis"]) == 3:
        return CRS.from_epsg(4326) if "WGS 84" in system["name"] else crs
    return crs


def ground_pixel(crs: CRS, transform: rasterio.Affine, shape) -> tuple[float, float]:
    """
    Size of the middle pixel on the ground in metres, down and across.

    The numbers in the file cannot be used directly: they may be degrees or feet, and web map
    coordinates are stretched, in Delhi by 14 percent and in London by 60.
    """
    row, column = shape[0] / 2, shape[1] / 2
    step = 50  # pixels: far enough for exact arithmetic, near enough to be local
    points = [transform @ p for p in
              ((column, row - step), (column, row + step), (column - step, row),
               (column + step, row))]
    east, north = change_coordinates(crs, "EPSG:4326", *zip(*points, strict=True))
    east = [(x - east[0] + 180) % 360 - 180 for x in east]  # the date line is no gap
    latitude = math.radians(sum(north) / 4)
    bend = 1 - 0.00669438 * math.sin(latitude) ** 2  # the Earth is not quite a ball (WGS 84)
    per_east = math.radians(1) * 6378137 / math.sqrt(bend) * math.cos(latitude)
    per_north = math.radians(1) * 6378137 * (1 - 0.00669438) / bend ** 1.5
    return tuple(
        math.hypot((east[b] - east[a]) * per_east, (north[b] - north[a]) * per_north) / (2 * step)
        for a, b in ((0, 1), (2, 3)))


def _border(bands: np.ndarray, notes: list[str]) -> np.ndarray:
    """
    False where one fill value reaches in from the edge in all bands, as around a turned satellite
    scene. Files should mark it, but many do not. Dark places inside the photo are left alone.
    """
    kind = bands.dtype
    fills = [0, *([np.iinfo(kind).max] if kind.kind in "ui" and kind != np.uint8 else []),
             *([-9999, -32768, -32767] if kind.kind in "if" else [])]
    empty = np.zeros(bands.shape[1:], bool)
    for fill in fills:
        same = (bands == fill).all(0)
        for axis in (0, 1):
            for way in (1, -1):
                look = same[::way] if axis == 0 else same[:, ::way]
                run = np.logical_and.accumulate(look, axis)
                empty |= run[::way] if axis == 0 else run[:, ::way]
    if empty.mean() < 0.005 or empty.all():
        return np.ones_like(empty)
    notes.append(f"an empty border ({empty.mean():.0%} of the photo) was left out")
    return ~empty


def _to_eight_bits(bands: np.ndarray, valid: np.ndarray, notes: list[str]) -> np.ndarray:
    """
    Stretch deeper pictures to 0..255, each colour by itself. Satellites give their colours in
    different ranges, and one stretch for all makes the photo green (Cartosat-2S) or blue.
    """
    if bands.dtype == np.uint8:
        return bands
    kind = f"{bands.dtype.itemsize * 8}-bit"
    bands = bands.astype(np.float32)
    seen = [band[valid & np.isfinite(band)] for band in bands]
    if not all(values.size for values in seen):
        raise PhotoError("the photo has no usable pixels")
    seen = [values[:: max(1, values.size // 1_000_000)] for values in seen]
    ranges = [np.percentile(values, (0.5, 99.5)) for values in seen]
    whole = np.percentile(np.concatenate(seen), (0.5, 99.5))
    ranges = [whole if low == high else (low, high) for low, high in ranges]  # a flat band
    said = ", ".join(dict.fromkeys(f"{low:.6g}..{high:.6g}" for low, high in ranges))
    notes.append(f"{kind} colours were stretched to 0..255, each by itself, from {said}")
    low, high = (np.array(side, np.float32)[:, None, None] for side in zip(*ranges, strict=True))
    stretched = (np.where(np.isnan(bands), low, bands) - low) / np.maximum(high - low, 1e-9) * 255
    return stretched.clip(0, 255).round().astype(np.uint8)


def _smaller(shape, most_pixels: int) -> tuple[tuple[int, int], int]:
    """The size to read, and how many pixels become one along each side."""
    factor = max(1, math.ceil(math.sqrt(shape[0] * shape[1] / most_pixels)))
    return tuple(max(1, round(side / factor)) for side in shape), factor


def _note_smaller(factor: int, shape, notes: list[str]) -> None:
    if factor > 1:
        notes.append(f"the photo was read {factor} times smaller, as {shape[1]} x {shape[0]} "
                     "pixels, to fit in memory. Cut out a part to keep its full detail")


def open_tiff(path: Path):
    """
    Open a TIFF and nothing else. A tag inside the file can name another file or web address for its
    smaller copies, and GDAL would follow it.
    """
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        return rasterio.open(path, driver="GTiff", OVERVIEW_LEVEL="NONE")


def _read_tiff(path: Path, most_pixels: int,
               chosen: tuple[int, ...] | None) -> tuple[Photo, int]:
    notes = []
    with open_tiff(path) as file:
        shape, factor = _smaller(file.shape, most_pixels)
        colours = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
        kinds = list(file.colorinterp)
        if chosen:
            if len(chosen) != 3 or not all(1 <= band <= file.count for band in chosen):
                raise PhotoError(f"name three bands between 1 and {file.count} for red, green and "
                                 "blue")
            bands = list(chosen)
        elif all(colour in kinds for colour in colours):
            bands = [kinds.index(colour) + 1 for colour in colours]
        else:
            plain = [i + 1 for i, kind in enumerate(kinds) if kind != ColorInterp.alpha]
            bands = plain[:3] if len(plain) >= 3 else plain[:1] * 3
            if len(plain) == 4:
                bands = plain[2::-1]
                notes.append("the file does not name its four bands, so they were read as blue, "
                             "green, red and infrared, the order of most satellites. If the "
                             "colours look wrong, state the colour bands (--bands) as 1 2 3")
            elif len(plain) > 3:
                notes.append("the file does not say which bands are red, green and blue, so the "
                             "first three were used")
        if np.dtype(file.dtypes[0]).kind not in "uif":
            raise PhotoError("the TIFF holds complex numbers (radar data?), not a photo")
        data = file.read(bands, out_shape=(3, *shape), resampling=Resampling.average)
        valid = file.dataset_mask(out_shape=shape) > 0
        palette = file.colormap(1) if kinds[0] == ColorInterp.palette else None
        if palette:
            data = file.read([1], out_shape=(1, *shape), resampling=Resampling.nearest)
            table = np.array([palette.get(i, (0, 0, 0, 0))[:3] for i in range(256)], np.uint8)
            data = table[data[0]].transpose(2, 0, 1)
        crs, transform = file.crs, file.transform
        full = file.shape
    valid &= np.isfinite(data).all(0) if data.dtype.kind == "f" else True
    valid &= _border(data, notes)
    rgb = _to_eight_bits(data, valid, notes).transpose(1, 2, 0)
    _note_smaller(factor, shape, notes)
    transform = transform @ transform.scale(full[1] / shape[1], full[0] / shape[0])
    if crs is None or transform.is_identity:
        return Photo(rgb, valid, notes=notes), factor
    try:
        crs = on_the_map(crs)
        pixel = ground_pixel(crs, transform, shape)
    except (RasterioError, CPLE_BaseError, ArithmeticError, ValueError) as error:
        raise PhotoError(f"the coordinates in the file cannot be used ({error})") from error
    if not all(math.isfinite(side) and SCALE_RANGE[0] <= side <= SCALE_RANGE[1] * factor
               for side in pixel):
        raise PhotoError(f"the coordinates in the file give a pixel size of {pixel[0]:.3g} m, "
                         "which cannot be right for a photo from above")
    return Photo(rgb, valid, pixel, crs, transform, notes), factor


def _deep_colours(path: Path) -> np.ndarray | None:
    """The bands of a colour PNG with 16 bits. None for every other picture."""
    with open(path, "rb") as file:
        bits, kind = file.read(26)[24:26]
    if bits != 16 or kind not in (2, 6):
        return None
    with rasterio.open(path, driver="PNG") as file:
        return file.read([1, 2, 3])


def _read_picture(path: Path, most_pixels: int) -> tuple[Photo, int]:
    notes = []
    with Image.open(path, formats=PICTURES) as file:
        if file.width * file.height > PILLOW_LIMIT:
            raise PhotoError(f"the picture is too large ({file.width} x {file.height} pixels). "
                             "Cut out a part, or save it as TIFF, which can be read in pieces")
        deep = _deep_colours(path) if file.format == "PNG" else None
        if deep is not None:  # Pillow would cut 16 bits to 8
            valid = _border(deep, notes)
            file = Image.fromarray(_to_eight_bits(deep, valid, notes).transpose(1, 2, 0))
        file = ImageOps.exif_transpose(file)
        shape, factor = _smaller((file.height, file.width), most_pixels)
        if file.mode.startswith(("I", "F")):
            deep = np.asarray(file)[None]
            whole = np.ones(deep.shape[1:], bool)
            grey = _to_eight_bits(deep, whole, notes)[0]
            file = Image.fromarray(grey)
        see_through = file.mode in ("RGBA", "LA", "PA") or "transparency" in file.info
        alpha = file.convert("RGBA").getchannel("A") if see_through else None
        file = file.convert("RGB")
        if factor > 1:
            file = file.resize(shape[::-1], Image.Resampling.BOX)
            alpha = alpha and alpha.resize(shape[::-1], Image.Resampling.BOX)
        valid = np.asarray(alpha) > 127 if alpha else np.ones(shape, bool)
        _note_smaller(factor, shape, notes)
        return Photo(np.asarray(file).copy(), valid, notes=notes), factor


def read_photo(path: str | Path, metres_per_pixel: float | None = None,
               most_pixels: int = MOST_PIXELS, bands: tuple[int, ...] | None = None) -> Photo:
    """
    metres_per_pixel   for photos without coordinates. It may stay unknown
    bands              the numbers of the red, green and blue band of a TIFF, counted from 1
    """
    path = Path(path)
    if path.is_dir():
        raise PhotoError(f"{path} is a folder. Give one photo")
    if not path.exists():
        raise PhotoError(f"No such file: {path}")
    if metres_per_pixel is not None and not SCALE_RANGE[0] <= metres_per_pixel <= SCALE_RANGE[1]:
        raise PhotoError(f"the metres per pixel must be between {SCALE_RANGE[0]} and "
                         f"{SCALE_RANGE[1]}, not {metres_per_pixel}")
    with open(path, "rb") as file:
        start = file.read(4)
    if not start:
        raise PhotoError(f"{path.name} is empty")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # checked above
            if start[:2] in (b"II", b"MM"):
                photo, factor = _read_tiff(path, most_pixels, bands)
            else:
                photo, factor = _read_picture(path, most_pixels)
    except PhotoError:
        raise
    except Image.DecompressionBombError as error:
        raise PhotoError("the picture is too large. Cut out a part first") from error
    except (UnidentifiedImageError, RasterioIOError) as error:
        if "read" in str(error).lower() and start[:2] in (b"II", b"MM"):
            raise PhotoError(f"{path.name} is cut off or damaged") from error
        raise PhotoError(f"{path.name} is not a picture that can be read. "
                         "Use PNG, JPG or TIFF") from error
    except (OSError, SyntaxError, ValueError, RasterioError) as error:
        raise PhotoError(f"{path.name} is cut off or damaged") from error
    if min(photo.rgb.shape[:2]) < SMALLEST_SIDE:
        raise PhotoError(f"the photo is too small: each side needs {SMALLEST_SIDE} pixels")
    if not photo.valid.any():
        raise PhotoError("the photo has no usable pixels")
    if photo.rgb[::4, ::4][photo.valid[::4, ::4]].std() < 4:
        photo.notes.append("the photo is almost one colour, so its heights mean nothing")
    if photo.pixel is None and metres_per_pixel is not None:
        photo.pixel = (metres_per_pixel * factor,) * 2
    elif metres_per_pixel is not None:
        photo.notes.append("the scale in the file was used, not the one you gave")
    return photo
