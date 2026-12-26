"""
Fetch the Indian test scenes: a satellite photo and a surface measured from satellite stereo photos.

    python -m scripts.fetch_india        # 6 scenes around Joshimath, about 53 MB

Writes data/scenes_in/<name>/ with
    photo.tif   uint8 RGB, UTM 44N, 0.5 m pixels averaged from the original of about 0.39 m
    dsm.tif     float32 m, surface from stereo photos in its own 2 m cells, untouched
    dem.tif     float32 m, Copernicus GLO-30 in its own grid
    srtm.tif    float32 m, NASADEM in its own grid
    scene.json  sources, dates, zero levels, licences, quality numbers, checksums

These are not laser scenes. The surface was computed from other photos of the same two days, so it
has errors of its own, mostly in forest, on steep slopes and in shadow (see docs/DATA.md). They have
their own folder, because scripts/evaluate_scenes.py expects laser heights.

Nothing is moved, neither up nor sideways. scene.json tells how far the photo lies from the surface
(quality.alignment) and how far the coarse elevation models do. Only windows of the two large
files are read.

Photo and surface are CC BY-NC 4.0: not for commercial use, and not to be shipped with this project.
"""

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform, transform_bounds

from scripts.fetch_scenes import (
    DEM_ATTRIBUTION,
    GDAL,
    SRTM,
    fetch_dem,
    fetch_srtm,
    grid_bounds,
    is_done,
    pixel_hash,
    read_part,
    scene_grid,
    write_record,
    write_tif,
)
from src.terrain import Elevation, on_coarse_grid, read_elevation, smooth

LIST = Path(__file__).parents[1] / "splits" / "scenes_in.json"
CRS = "EPSG:32644"  # UTM 44N
CELL = 2.0  # metres, of the stereo surface
PHOTO = ("https://oin-hotosm-temp.s3.amazonaws.com/614ab02a8c56070006259d3d/2/"
         "614ab02a8c56070006259d40.tif")
STEREO = ("https://zenodo.org/api/records/4558692/files/"
          "Chamoli_Feb2021_Composite_DEM2m_order_PHR_{}.tif/content")
DATES = {
    "photo": "2021-02-10, between 05:00 and 06:00 UTC (WorldView-3 image 10400100656B6900)",
    "dsm": ["2021-02-10", "2021-02-11"],
}
ATTRIBUTION = [
    "Photo: © 2021 Maxar Technologies, Open Data Program, from OpenAerialMap, CC BY-NC 4.0",
    "Surface: Shean et al. (2021), Chamoli Disaster Post-event 2-m DEM Composite, CC BY-NC 4.0, "
    "https://doi.org/10.5281/zenodo.4558692. Pléiades © CNES 2021 and Airbus DS",
    DEM_ATTRIBUTION,
]
SUN = 40, 152  # degrees above the horizon and from north, computed for 05:30 UTC
FINE, WIDE = 2.0, 20.0  # metres: shapes between these sizes are compared
REACH = 20  # cells: the largest shift looked for
PATCHES = 4  # along each side
CLEAR = 0.35  # correlation from which the shift of a patch is trusted
GROSS = 10.0  # metres: a difference that no roof or tree explains in a 30 m cell


# ---------------------------------------------------------------- the shift between the two


def shading(heights: np.ndarray) -> np.ndarray:
    """How brightly the sun lights each cell of a surface with north up. No cast shadows."""
    south, east = np.gradient(heights, CELL)
    up, around = np.radians(SUN)
    lit = np.sin(up) - np.cos(up) * (np.sin(around) * east - np.cos(around) * south)
    return np.clip(lit / np.sqrt(1 + east**2 + south**2), 0, None).astype(np.float32)


def best_place(patch: np.ndarray, wide: np.ndarray) -> tuple[float, float, float]:
    """Row and column in `wide` where `patch` fits best, to a part of a cell, and how well."""
    patch = patch - patch.mean()
    shape = [a + b - 1 for a, b in zip(patch.shape, wide.shape, strict=True)]

    def slide(values, over):
        """Sum of the products at every place where `over` lies fully inside `values`."""
        product = np.fft.rfft2(values, shape) * np.fft.rfft2(over[::-1, ::-1], shape)
        return np.fft.irfft2(product, shape)[tuple(
            slice(n - 1, m) for n, m in zip(over.shape, values.shape, strict=True))]

    ones = np.ones_like(patch)
    spread = slide(wide**2, ones) - slide(wide, ones) ** 2 / patch.size
    fit = slide(wide, patch) / np.sqrt(np.maximum(spread, 1e-9) * (patch**2).sum())
    row, column = np.unravel_index(np.argmax(fit), fit.shape)
    place = []
    for at, line in ((row, fit[:, column]), (column, fit[row])):
        if 0 < at < len(line) - 1:  # the top of a parabola through three points
            before, top, after = line[at - 1 : at + 2]
            at = at + (before - after) / (2 * (before - 2 * top + after))
        place.append(float(at))
    return *place, float(fit[row, column])


def measure_shift(photo: np.ndarray, grid, stereo: Elevation) -> dict:
    """
    How far east and north the surface lies from the same things in the photo.

    The photo's brightness is compared with the surface as the sun would light it. Steep slopes,
    houses and trees show in both. Compared with single trees, a boulder and a hall found by eye,
    the result was right within about 2 m to the east and 4 m to the north. North is less sure,
    because the shadows of trees and houses fall that way and pull the photo's dark parts along.
    """
    bright = np.zeros(stereo.heights.shape, np.float32)
    reproject(np.sqrt(photo.mean(0, dtype=np.float32)), bright, src_transform=grid[0], src_crs=CRS,
              dst_transform=stereo.transform, dst_crs=CRS, resampling=Resampling.average)
    whole = np.where(np.isfinite(stereo.heights), stereo.heights, np.nanmean(stereo.heights))
    seen, lit = (smooth(a, (CELL, CELL), FINE) - smooth(a, (CELL, CELL), WIDE)
                 for a in (bright, shading(whole)))

    def shift(rows, columns):
        around = lit[rows.start - REACH : rows.stop + REACH,
                     columns.start - REACH : columns.stop + REACH]
        row, column, fit = best_place(seen[rows, columns], around)
        return (column - REACH) * CELL, (REACH - row) * CELL, fit

    edges = [np.linspace(REACH + 1, n - REACH - 1, PATCHES + 1).astype(int) for n in seen.shape]
    rows, columns = ([slice(a, b) for a, b in zip(e, e[1:], strict=False)] for e in edges)
    parts = np.array([shift(r, c) for r in rows for c in columns])
    clear = parts[parts[:, 2] >= CLEAR]
    east, north, fit = shift(*(slice(e[0], e[-1]) for e in edges))
    return {
        "dsm_east_of_photo_m": round(east, 1),
        "dsm_north_of_photo_m": round(north, 1),
        "distance_m": round(float(np.hypot(east, north)), 1),
        "correlation": round(fit, 2),
        "clear_patches": f"{len(clear)} of {len(parts)}",
        "median_of_clear_patches_m": [round(float(v), 1) for v in np.median(clear[:, :2], 0)]
        if len(clear) else None,
        "spread_of_clear_patches_m": [round(float(v), 1) for v in clear[:, :2].std(0)]
        if len(clear) else None,
        "note": "Measured, not corrected: photo.tif and dsm.tif are where their publishers put "
                "them. Sure to about 2 m to the east and 4 m to the north.",
    }


def against_model(stereo: Elevation, model: Elevation) -> dict:
    """The surface averaged to the cells of a coarse model, minus that model. Same zero level."""
    place = SimpleNamespace(transform=stereo.transform, crs=stereo.crs)
    cells = on_coarse_grid(stereo.heights, place, model)
    full = np.isfinite(cells) & np.isfinite(model.heights)
    if full.sum() < 10:
        return {"cells": int(full.sum())}
    off = (cells - model.heights)[full]
    middle = float(np.median(off))
    return {
        "cells": int(full.sum()),
        "dsm_minus_model_median_m": round(middle, 2),
        "dsm_minus_model_mean_m": round(float(off.mean()), 2),
        "robust_spread_m": round(1.4826 * float(np.median(np.abs(off - middle))), 2),
        "rmse_m": round(float(np.sqrt((off**2).mean())), 2),
        "rmse_without_bias_m": round(float(off.std()), 2),
        "share_over_10m_from_median": round(float((np.abs(off - middle) > GROSS).mean()), 3),
        "correlation": round(float(np.corrcoef(cells[full], model.heights[full])[0, 1]), 4),
    }


def who_stands_alone(stereo: Elevation, dem: Elevation, srtm: Elevation) -> dict:
    """
    The share of 30 m cells in which one of the three is more than 10 m above both others, or below
    both, after a steady difference is taken out. That one is then probably wrong.
    """
    place = SimpleNamespace(transform=stereo.transform, crs=stereo.crs)
    layers = np.stack([on_coarse_grid(stereo.heights, place, dem), dem.heights, srtm.heights])
    layers = layers[:, np.isfinite(layers).all(0)]
    shares = {}
    for i, name in enumerate(("stereo", "copernicus", "srtm")):
        off = layers[i] - np.delete(layers, i, 0)
        off -= np.median(off, 1, keepdims=True)
        shares[name] = round(float(((off > GROSS).all(0) | (off < -GROSS).all(0)).mean()), 3)
    return shares


def surface_summary(heights: np.ndarray, pairs: np.ndarray, spread: np.ndarray) -> dict:
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(heights, CELL))))
    repeated = (pairs >= 2) & np.isfinite(spread)
    return {
        "missing_share": round(float(np.isnan(heights).mean()), 5),
        "lowest_m": round(float(np.nanmin(heights)), 1),
        "highest_m": round(float(np.nanmax(heights)), 1),
        "median_slope_deg": round(float(np.nanmedian(slope)), 1),
        "mean_number_of_stereo_pairs": round(float(np.nanmean(pairs)), 2),
        # one pair cannot be compared with itself, so there the spread is not known
        "spread_between_pairs_median_m": round(float(np.median(spread[repeated])), 2)
        if repeated.any() else None,
        "spread_between_pairs_p90_m": round(float(np.percentile(spread[repeated], 90)), 2)
        if repeated.any() else None,
    }


# ---------------------------------------------------------------- fetching


def fetch_photo(grid) -> np.ndarray:
    bounds = transform_bounds(CRS, "EPSG:4326", *grid_bounds(grid), densify_pts=21)
    part = read_part("/vsicurl/" + PHOTO, bounds, 0)
    photo = np.zeros((3, *grid[1:]), np.uint8)
    if part is not None:
        reproject(part[0], photo, src_transform=part[1], src_crs="EPSG:4326",
                  dst_transform=grid[0], dst_crs=CRS, resampling=Resampling.average)
    blank = float((photo == 0).all(0).mean())
    if blank > 0.01:
        raise ValueError(f"{blank:.0%} of the photo is blank")
    return photo


def fetch_stereo(grid) -> tuple[dict[str, np.ndarray], rasterio.Affine]:
    """The cells that touch the scene: heights, number of stereo pairs, spread between them."""
    found = {}
    for kind in ("wmean", "count", "nmad"):
        part = read_part("/vsicurl/" + STEREO.format(kind), grid_bounds(grid), CELL)
        if part is None:
            raise ValueError("the stereo surface does not reach this place")
        found[kind], corner, _ = part
    missing = float((found["wmean"] == -9999).mean())
    if missing > 0.01:
        raise ValueError(f"{missing:.0%} of the stereo surface is missing")
    return found, corner


def fetch_scene(scene: dict, out: Path) -> str:
    """Fetch one scene into a temporary folder and rename it when complete."""
    folder, part, start = out / scene["name"], out / f".{scene['name']}.part", time.time()
    if is_done(folder, scene):
        return "already there"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    grid = scene_grid(scene)
    with rasterio.Env(**GDAL):
        photo = fetch_photo(grid)
        stereo, corner = fetch_stereo(grid)
        dem, dem_grid, dem_urls = fetch_dem(grid_bounds(grid), CRS)
        srtm, srtm_grid, srtm_urls = fetch_srtm(grid_bounds(grid), CRS)
        write_tif(part / "photo.tif", photo, CRS, grid[0])
        write_tif(part / "dsm.tif", stereo["wmean"], CRS, corner)
        write_tif(part / "dem.tif", dem, "EPSG:4326", dem_grid[0])
        write_tif(part / "srtm.tif", srtm, "EPSG:4326", srtm_grid[0])
    surface = read_elevation(part / "dsm.tif", "wgs84")
    level = surface.counted_from("egm2008")
    models = (read_elevation(part / "dem.tif", "egm2008"),
              read_elevation(part / "srtm.tif", "egm96").counted_from("egm2008"))
    pairs, spread = (np.where(stereo[k][0] == -9999, np.nan, stereo[k][0])
                     for k in ("count", "nmad"))
    (lon,), (lat,) = transform(CRS, "EPSG:4326", [scene["x"]], [scene["y"]])
    layers = {"photo": photo, "dsm": stereo["wmean"], "dem": dem, "srtm": srtm}
    write_record(part, {
        "request": scene,
        "lon_lat": [round(lon, 6), round(lat, 6)],
        "dates": DATES,
        "height_system": {
            "dsm": "WGS 84 ellipsoid (EPSG:4979)",
            "dem": "EGM2008 (EPSG:3855)",
            "srtm": SRTM["heights"],
            "egm2008_minus_dsm_m": round(float(np.nanmean(level.heights - surface.heights)), 3),
            "note": "Nothing was shifted. EGM2008 height = dsm + egm2008_minus_dsm_m.",
        },
        "quality": {
            "surface": surface_summary(surface.heights, np.nan_to_num(pairs), spread),
            "alignment": measure_shift(photo, grid, surface),
            "against_copernicus": against_model(level, models[0]),
            "against_srtm": against_model(level, models[1]),
            "share_where_one_stands_alone": who_stands_alone(level, *models),
        },
        "attribution": ATTRIBUTION,
        "licence": {
            "photo": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
            "dsm": "CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/",
            "dem": "free use, credit required",
        },
        "urls": {"photo": [PHOTO], "dsm": [STEREO.format("wmean")], "dem": dem_urls},
        "srtm": SRTM | {"urls": srtm_urls},
        "sha256_of_pixels": {k: pixel_hash(v) for k, v in layers.items()},
        "fetched": time.strftime("%Y-%m-%d"),
    })
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(part, folder)
    size = sum(f.stat().st_size for f in folder.iterdir()) / 1e6
    return f"{size:.1f} MB in {time.time() - start:.0f} s"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", type=Path, default=LIST, help="JSON list of scenes")
    parser.add_argument("--out", type=Path, default=Path("data/scenes_in"))
    parser.add_argument("--only", default="", help="fetch only scenes whose name has this text")
    args = parser.parse_args(argv)
    # arrays are passed with their transforms, so this rasterio warning has no meaning here
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    scenes = [s for s in json.loads(args.list.read_text("utf-8")) if args.only in s["name"]]
    failed = 0
    for i, scene in enumerate(scenes, 1):
        try:
            message = fetch_scene(scene, args.out)
        except Exception as error:  # one broken scene must not stop the others
            failed += 1
            message = f"FAILED {type(error).__name__}: {error}"
        print(f"[{i}/{len(scenes)}] {scene['name']}: {message}", flush=True)
    if failed:
        sys.exit(f"{failed} of {len(scenes)} scenes failed. Run the command again to retry only "
                 "those.")


if __name__ == "__main__":
    main()
