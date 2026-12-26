"""From a photo to heights: the steps that the command, the web app and the scoring all share."""

import json
import math
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from src.buildings import find_buildings, write_buildings
from src.datum import CODES, DATUMS, shift_on_grid
from src.glb import write_glb
from src.height_model import HeightModel
from src.lean import straighten
from src.photo import Photo, ground_pixel
from src.scores import TileScores
from src.terrain import (
    COPERNICUS,
    COPERNICUS_CREDIT,
    UNNAMED,
    Elevation,
    TerrainError,
    absolute_heights,
    adjust_to_points,
    fetch_copernicus,
    is_coarse,
    on_coarse_grid,
    on_photo_grid,
    read_elevation,
    write_geotiff,
)

COARSEST = 10.0  # metres per pixel: the photo helped up to here, and nothing coarser was tested
# The network enlarges every photo to its own pixels, so the area sets the time: about 3 seconds for
# a square kilometre on a laptop. Coarse photos can show whole regions.
COARSE = 3.0  # metres per pixel
LARGEST_REGION = 100.0  # square kilometres in a photo with pixels above COARSE
OTHER_ZERO = 20.0  # metres: a steady difference this large is another zero level, not bad heights
ABOUT_BUILDINGS = ("found by height and looks, not by a map. In tests on American cities, 4 of 5 "
                   "entries were buildings and a third of all buildings was missing. Houses that "
                   "touch are one entry")
SAME_ZERO = 10.0  # metres: no hint about zero levels below this
UNKNOWN_SCALE = 0.5  # metres per pixel assumed for a photo that does not say
LEANS = 0.1  # metres sideways per metre of height, about 6 degrees: below this a photo is straight
# Both versions of the surface are always saved. Which one is closer depends on what it is compared
# with: laser heights show buildings, coarse models such as SRTM do not.
WITH_BUILDINGS = "surface_with_buildings_and_trees.tif"
LARGE_SHAPES = "surface_large_shapes_only.tif"


@dataclass
class Result:
    photo: Photo
    kind: str  # "relative", "above ground" or "absolute"
    above_ground: np.ndarray
    surface: np.ndarray | None = None  # absolute heights
    datum: str = ""  # what the absolute heights count from, in words
    zero: str | None = None  # the same as a key of DATUMS, when it is one of those
    coarse: np.ndarray | None = None  # the elevation model on the photo's pixels
    reference: np.ndarray | None = None
    scores: dict | None = None  # this result against the reference
    baseline: dict | None = None  # the elevation model alone against the reference
    spread: np.ndarray | None = None  # how wrong each height probably is, if the network can tell
    seen: np.ndarray | None = None  # after putting upright: False where buildings hid the ground
    estimated: bool = True  # False when the pixels were too large for the network
    notes: list[str] = field(default_factory=list)
    credits: list[str] = field(default_factory=list)

    @property
    def heights(self) -> np.ndarray:
        return self.above_ground if self.surface is None else self.surface


def find_elevation(photo: Photo, choice: str | Path, cache: Path,
                   zero: str | None = None) -> Elevation | None:
    """
    `choice` is a file, "none", or "copernicus" to fetch the free global model.
    `zero` states what the heights of a file count from, when it does not say.
    """
    if choice == "none" or (choice == "copernicus" and photo.crs is None):
        return None
    if choice != "copernicus":
        return read_elevation(choice, zero, around=photo)
    try:
        return fetch_copernicus(photo, cache)
    except TerrainError as error:  # without internet the photo alone still gives heights
        photo.notes.append(f"{error}. These are heights above ground, not absolute")
        return None


def _lean_note(lean: tuple[float, float]) -> str | None:
    amount = math.hypot(*lean)
    if amount < LEANS:
        return None
    return (f"this photo was taken about {math.degrees(math.atan(amount)):.0f} degrees away from "
            f"straight above, so a roof 20 m high lies about {20 * amount:.0f} m beside its foot")


def _compare(heights, reference) -> dict:
    scores = TileScores()
    both = np.isfinite(heights) & np.isfinite(reference)
    scores.add("photo", np.where(both, heights, 0), np.where(both, reference, 0), both)
    result = scores.summary()["all"]
    result["RMSE without bias"] = None if result["RMSE"] is None else \
        max(0, result["RMSE"] ** 2 - result["bias"] ** 2) ** 0.5
    return result


def _about_the_zero_level(ours: str, reference: Elevation, result: "Result") -> str | None:
    """
    What to say when one side of a comparison does not name its zero level.

    ours   what our heights count from: the name of the elevation file, or the points
    """
    theirs = f"the reference ({reference.source})"
    if reference.zero and result.zero:
        return None
    silent, other = (theirs, "ours") if reference.zero is None else (ours, "that of the reference")
    said = f"{silent} does not say which zero level it counts from, so it was taken as "
    if silent == theirs and reference.datum != UNNAMED:
        said = f"{silent} counts from {reference.datum}, which was taken as "
    elif silent == ours and result.datum != UNNAMED:
        said = f"{silent} counts from {result.datum}, which was taken as "
    said += f"the same as {other}"
    bias = result.scores["bias"]
    if bias is None or abs(bias) < SAME_ZERO:
        return said
    away = f"{said}. But our heights are {bias:+.0f} m away, which "
    known = result.zero or reference.zero
    if known:
        grid = reference.crs, reference.transform, reference.heights.shape
        way = 1 if reference.zero is None else -1
        left = {zero: abs(bias - way * float(shift_on_grid(zero, known, *grid).mean()))
                for zero in DATUMS if zero != known}
        fits = min(left, key=left.get)
        if left[fits] < abs(bias) / 4:
            return (f"{away}fits heights above {DATUMS[fits]}. State that and the scores will be "
                    "right")
    if abs(bias) < OTHER_ZERO:
        return said
    return (f"{away}looks like another zero level. 'RMSE without bias' leaves that difference out")


def _why_unused(photo: Photo, pixel: tuple[float, float]) -> str | None:
    """Why the network does not look at a photo, if it does not."""
    if max(pixel) > COARSEST * 1.02:  # 10 m on the map can be 10.004 m on the ground
        return f"pixels above {COARSEST:g} m do not show buildings or groups of trees"
    region = photo.valid.size * pixel[0] * pixel[1] / 1e6
    if max(pixel) > COARSE and region > LARGEST_REGION:
        return (f"the photo shows {region:,.0f} square kilometres, which would take too long. Cut "
                f"out a smaller part of at most {LARGEST_REGION:g} to add its detail")
    return None


def estimate(photo: Photo, model: HeightModel, elevation: Elevation | None = None, points=None,
             reference: Elevation | None = None, datum: str | None = None, upright: bool = False,
             **how) -> Result:
    """
    elevation   a coarse elevation model around the photo. It makes the heights absolute.
    points      measured (x, y, height) in the photo's coordinates
    reference   better heights of the same place, to score the result against
    datum       what the result shall count from, a key of DATUMS (as the elevation model does)
    upright     in a photo taken from the side, move roofs back over their feet
    """
    notes = list(photo.notes)
    pixel = photo.pixel or (UNKNOWN_SCALE,) * 2
    spread = seen = None
    if photo.pixel is None:
        notes.append(f"the scale of the photo is unknown, so heights are relative: {UNKNOWN_SCALE}"
                     " m per pixel was assumed. Give the metres per pixel to get metres")
    unused = _why_unused(photo, pixel)
    if unused:
        above = np.zeros(photo.valid.shape, np.float32)
        notes.append(f"{unused}, so only the elevation model is used")
        if elevation is None:
            raise TerrainError(f"{unused}, so an elevation model is needed")
    else:
        rgb = photo.rgb
        if not photo.valid.all():  # an empty border must not look like a building
            rgb = np.where(photo.valid[..., None], rgb, rgb[photo.valid].mean(0).astype(np.uint8))
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        found = model.look(image, pixel, **how)
        above = found["height"].numpy()
        spread = found["spread"].numpy() if "spread" in found else None
        lean = tuple(found["lean"].tolist()) if "lean" in found else (0.0, 0.0)
        note = _lean_note(lean)
        if note and upright:
            moved = straighten(np.where(photo.valid, above, np.nan),
                               tuple(part / side for part, side in zip(lean, pixel, strict=True)))
            above, seen = moved.height, moved.seen
            spread = None if spread is None else moved.take(spread)
            photo = replace(photo, rgb=moved.take(photo.rgb),
                            valid=moved.take(photo.valid) & np.isfinite(above))
            note += (f". Buildings were put upright. They had hidden {1 - seen.mean():.0%} of the "
                     "ground, which takes the height next to it")
        notes += [note] if note else []
    above = np.where(photo.valid, above, np.nan).astype(np.float32)

    result = Result(photo, "relative" if photo.pixel is None else "above ground", above,
                    notes=notes, estimated=not unused, seen=seen,
                    spread=None if spread is None else np.where(photo.valid, spread, np.nan))
    if photo.crs is None:
        if elevation or points or reference:
            raise TerrainError("elevation, points and reference heights need a photo with "
                               "coordinates (a GeoTIFF)")
        return result
    if elevation is not None:
        if datum:
            elevation = elevation.counted_from(datum)
        result.surface = absolute_heights(photo, above, elevation)
        result.coarse = np.where(photo.valid, on_photo_grid(elevation, photo), np.nan)
        result.kind, result.datum, result.zero = "absolute", elevation.datum, elevation.zero
        if elevation.source == COPERNICUS:
            result.credits.append(f"Elevation model: {COPERNICUS}, {COPERNICUS_CREDIT}")
    if points:
        result.surface, note = adjust_to_points(photo, result.heights, points)
        if result.coarse is not None:  # or its score would only show another zero level
            result.coarse, _ = adjust_to_points(photo, result.coarse, points)
        result.notes.append(note)
        result.kind, result.datum = "absolute", "the zero level of your measured points"
        result.zero = None
    if reference is not None:
        if reference.zero and result.zero and reference.zero != result.zero:
            result.notes.append(f"the reference ({reference.source}) counts from "
                                f"{reference.datum}, so it was "
                                "converted before the comparison")
            reference = reference.counted_from(result.zero)
        result.reference = on_photo_grid(reference, photo, fill=False)
        if not (np.isfinite(result.reference) & photo.valid).any():
            raise TerrainError(f"{reference.source} does not cover the photo")
        ours, plain, truth = result.heights, result.coarse, result.reference
        if is_coarse(reference, photo):
            truth = reference.heights
            ours, plain = (None if h is None else on_coarse_grid(h, photo, reference)
                           for h in (ours, plain))
            cell = max(ground_pixel(reference.crs, reference.transform, truth.shape))
            result.notes.append(f"the reference has cells of {cell:.0f} m, so our heights were "
                                "averaged over each cell before the comparison")
        result.scores = _compare(ours, truth)
        if plain is not None:
            result.baseline = _compare(plain, truth)
            worse = None not in (result.scores["RMSE"], result.baseline["RMSE"]) and \
                result.scores["RMSE"] > result.baseline["RMSE"]
            if worse and is_coarse(reference, photo):
                result.notes.append(
                    "this reference is coarse and shows no single buildings, so the detail of the "
                    f"photo counts as an error here. {LARGE_SHAPES} is the version for such models")
        if result.scores["RMSE"] is None:
            result.notes.append("no cell of the reference lies fully inside the photo, so nothing "
                                "could be compared")
        elif result.surface is None:
            result.notes.append("these are heights above ground. A reference with absolute heights "
                                "cannot be compared with them")
        else:
            ours = "your table of points" if points else f"the elevation model ({elevation.source})"
            note = _about_the_zero_level(ours, reference, result)
            result.notes += [note] if note else []
    return result


def save(result: Result, folder: Path) -> dict[str, Path]:
    """Write the heights as GeoTIFF and a small description. Returns the files by name."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {"about": folder / "about.json"}
    if result.kind == "relative":
        files["relative"] = folder / "relative_height.tif"
        write_geotiff(files["relative"], result.above_ground, result.photo,
                      "relative height, no unit", "", unit=None)
    elif result.estimated:
        files["above_ground"] = folder / "height_above_ground.tif"
        write_geotiff(files["above_ground"], result.above_ground, result.photo,
                      "estimated height above ground", "")
    if result.surface is not None:
        if result.estimated:
            files["surface"] = folder / WITH_BUILDINGS
            write_geotiff(files["surface"], result.surface, result.photo,
                          "estimated surface height with buildings and trees", result.datum,
                          zero=result.zero)
        if result.coarse is not None:
            files["large_shapes"] = folder / LARGE_SHAPES
            write_geotiff(files["large_shapes"], result.coarse, result.photo,
                          "surface height, large shapes only", result.datum, zero=result.zero)
    if result.spread is not None and result.kind != "relative":
        files["uncertainty"] = folder / "uncertainty.tif"
        write_geotiff(files["uncertainty"], result.spread, result.photo,
                      "how wrong the height probably is", "")
    pixel = result.photo.pixel
    buildings = []
    if result.kind != "relative" and result.estimated:
        buildings = find_buildings(result.photo, result.above_ground, result.surface, result.spread)
    if buildings:
        files |= write_buildings(buildings, result.photo, folder, result.datum)
    if result.kind != "relative":
        place = {"heights_above": result.datum or "ground"}
        if result.photo.crs is not None:
            rows, columns = result.heights.shape
            place |= {"coordinates": result.photo.crs.to_string(),
                      "middle": list(result.photo.transform * (columns / 2, rows / 2))}
        with suppress(ValueError):  # without two known rows there is no surface
            files["model"] = write_glb(folder / "scene.glb", result.photo.rgb, result.heights,
                                       pixel, place)
    files["about"].write_text(json.dumps({
        "kind": result.kind, "heights_above": result.datum or "ground",
        "vertical_datum": CODES.get(result.zero),
        "metres_per_pixel": pixel and [round(side, 4) for side in pixel],
        "coordinates": result.photo.crs and result.photo.crs.to_string(),
        "scores_against_reference": result.scores and {
            WITH_BUILDINGS: result.scores, LARGE_SHAPES: result.baseline},
        "buildings": buildings and {"listed": len(buildings), "how": ABOUT_BUILDINGS} or None,
        "notes": result.notes, "credits": result.credits,
    }, indent=1))
    return files


def view(result: Result, path: Path, title: str) -> Path:
    """Write the 3D view as one page that opens without internet."""
    from src.viewer import write_viewer

    layers = {"Estimate": result.heights, "Reference": result.reference,
              "Elevation model": result.coarse}
    return write_viewer(
        path, result.photo.rgb, {name: h for name, h in layers.items() if h is not None},
        result.photo.pixel, title, absolute=result.kind == "absolute", datum=result.datum,
        scores=result.scores, notes=result.notes, credits=result.credits,
        spread=None if result.kind == "relative" else result.spread)
