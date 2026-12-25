"""From a photo to heights: the steps that the command, the web app and the scoring all share."""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from src.height_model import HeightModel
from src.photo import Photo, ground_pixel
from src.scores import TileScores
from src.terrain import (
    COPERNICUS,
    COPERNICUS_CREDIT,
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

COARSEST = 3.0  # metres per pixel: beyond this, houses are a few pixels and the network guesses
OTHER_ZERO = 20.0  # metres: a steady difference this large is another zero level, not bad heights
UNKNOWN_SCALE = 0.5  # metres per pixel assumed for a photo that does not say


@dataclass
class Result:
    photo: Photo
    kind: str  # "relative", "above ground" or "absolute"
    above_ground: np.ndarray
    surface: np.ndarray | None = None  # absolute heights
    datum: str = ""
    coarse: np.ndarray | None = None  # the elevation model on the photo's pixels
    reference: np.ndarray | None = None
    scores: dict | None = None  # this result against the reference
    baseline: dict | None = None  # the elevation model alone against the reference
    notes: list[str] = field(default_factory=list)
    credits: list[str] = field(default_factory=list)

    @property
    def heights(self) -> np.ndarray:
        return self.above_ground if self.surface is None else self.surface


def find_elevation(photo: Photo, choice: str | Path, cache: Path) -> Elevation | None:
    """`choice` is a file, "none", or "copernicus" to fetch the free global model."""
    if choice == "none" or (choice == "copernicus" and photo.crs is None):
        return None
    if choice != "copernicus":
        return read_elevation(choice)
    try:
        return fetch_copernicus(photo, cache)
    except TerrainError as error:  # without internet the photo alone still gives heights
        photo.notes.append(f"{error}. These are heights above ground, not absolute")
        return None


def _compare(heights, reference) -> dict:
    scores = TileScores()
    both = np.isfinite(heights) & np.isfinite(reference)
    scores.add("photo", np.where(both, heights, 0), np.where(both, reference, 0), both)
    result = scores.summary()["all"]
    if result["RMSE"] is not None:
        result["RMSE without bias"] = max(0, result["RMSE"] ** 2 - result["bias"] ** 2) ** 0.5
    return result


def estimate(photo: Photo, model: HeightModel, elevation: Elevation | None = None, points=None,
             reference: Elevation | None = None, detail: bool = True, **how) -> Result:
    """
    elevation   a coarse elevation model around the photo. It makes the heights absolute.
    points      measured (x, y, height) in the photo's coordinates
    reference   better heights of the same place, to score the result against
    detail      add what the photo shows to the elevation model. That is closer to real heights,
                but farther from other coarse models, which do not show single buildings either
    """
    notes = list(photo.notes)
    pixel = photo.pixel or (UNKNOWN_SCALE,) * 2
    if photo.pixel is None:
        notes.append(f"the scale of the photo is unknown, so heights are relative: {UNKNOWN_SCALE}"
                     " m per pixel was assumed. Give the metres per pixel to get metres")
    if max(pixel) > COARSEST:
        above = np.zeros(photo.valid.shape, np.float32)
        notes.append(f"pixels above {COARSEST} m do not show single buildings, so the photo adds "
                     "no detail and only the elevation model is used")
        if elevation is None:
            raise TerrainError(f"a photo with pixels above {COARSEST} m needs an elevation model")
    else:
        rgb = photo.rgb
        if not photo.valid.all():  # an empty border must not look like a building
            rgb = np.where(photo.valid[..., None], rgb, rgb[photo.valid].mean(0).astype(np.uint8))
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        above = model.heights(image, pixel, **how).numpy()
    above = np.where(photo.valid, above, np.nan).astype(np.float32)

    result = Result(photo, "relative" if photo.pixel is None else "above ground", above,
                    notes=notes)
    if photo.crs is None:
        if elevation or points or reference:
            raise TerrainError("elevation, points and reference heights need a photo with "
                               "coordinates (a GeoTIFF)")
        return result
    if elevation is not None:
        flat = np.zeros_like(above)
        result.surface = absolute_heights(photo, above if detail else flat, elevation)
        result.coarse = np.where(photo.valid, on_photo_grid(elevation, photo), np.nan)
        if not detail:
            result.notes.append("the detail of the photo was left out as you asked, so this is "
                                "the elevation model on the pixels of the photo")
        result.kind, result.datum = "absolute", elevation.datum
        if elevation.source == COPERNICUS:
            result.credits.append(f"Elevation model: {COPERNICUS}, {COPERNICUS_CREDIT}")
    if points:
        result.surface, note = adjust_to_points(photo, result.heights, points)
        result.notes.append(note)
        result.kind, result.datum = "absolute", "the zero level of the measured points"
    if reference is not None:
        result.reference = on_photo_grid(reference, photo)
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
            if detail and worse and is_coarse(reference, photo):
                result.notes.append(
                    "this reference is coarse and shows no single buildings, so the detail of the "
                    "photo counts as an error here. Leave the detail out to match such models")
        if result.surface is not None and abs(result.scores["bias"] or 0) > OTHER_ZERO:
            result.notes.append(
                f"our heights are {result.scores['bias']:+.0f} m away from the reference, "
                "which looks like another zero level (above sea level or above the ellipsoid). "
                "'RMSE without bias' leaves that difference out")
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
    else:
        files["above_ground"] = folder / "height_above_ground.tif"
        write_geotiff(files["above_ground"], result.above_ground, result.photo,
                      "estimated height above ground", "")
    if result.surface is not None:
        files["surface"] = folder / "surface_height.tif"
        write_geotiff(files["surface"], result.surface, result.photo, "estimated surface height",
                      result.datum)
    pixel = result.photo.pixel
    files["about"].write_text(json.dumps({
        "kind": result.kind, "heights_above": result.datum or "ground",
        "metres_per_pixel": pixel and [round(side, 4) for side in pixel],
        "coordinates": result.photo.crs and result.photo.crs.to_string(),
        "scores_against_reference": result.scores,
        "elevation_model_alone": result.baseline,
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
        scores=result.scores, notes=result.notes, credits=result.credits)
