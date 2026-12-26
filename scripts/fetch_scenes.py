"""Fetch small georeferenced scenes: photo, lidar surface, lidar ground and two free global DEMs.

    python -m scripts.fetch_scenes                                  # all 84, about 1 GB
    python -m scripts.fetch_scenes --list splits/scenes_fr.json     # the 24 test scenes

Writes data/scenes/<name>/ with
    photo.tif   uint8 RGB                    \\
    dsm.tif     float32 m, lidar surface      > one shared grid, in the source's own CRS
    dtm.tif     float32 m, lidar bare ground /
    dem.tif     float32 m, Copernicus GLO-30 in its own grid, at least 3 cells wider on every side
    srtm.tif    float32 m, NASADEM (SRTM of the year 2000), cut out in the same way
    scene.json  sources, dates, height systems, attribution, quality numbers, checksums

A scene that is complete except for srtm.tif only gets that file; the rest is not fetched again.

Heights keep the national height system of their source; Copernicus uses EGM2008, NASADEM EGM96.
Nothing is moved: scene.json holds the predicted difference between Copernicus and the national
heights (from the official geoid grids) and the measured one.

Sources, all free and anonymous:
    "ch"  swisstopo SWISSIMAGE, swissSURFACE3D Raster, swissALTI3D (pinned files, read remotely)
    "fr"  IGN BD ORTHO of one pinned year, LiDAR HD MNS and MNT (WMS, on their native pixels)
    both  Copernicus GLO-30 (AWS open data) and NASADEM (Microsoft Planetary Computer)
"""

import argparse
import calendar
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin
from rasterio.warp import reproject, transform, transform_bounds
from rasterio.windows import Window, from_bounds

NODATA = -9999.0
LISTS = [Path(__file__).parents[1] / "splits" / f"scenes_{c}.json" for c in ("ch", "fr")]
STEP = (
    1 / 128
)  # heights are rounded to 8 mm: far below lidar error (about 10 cm), and files shrink by a third
STRIP = 1024  # rows per remote read, so that a slow line loses little when a request fails
MARGIN = 4  # extra cells of the global models on each side
SWISS = "https://data.geo.admin.ch"
GDAL = dict(
    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
    GDAL_HTTP_MAX_RETRY="5",
    GDAL_HTTP_RETRY_DELAY="2",
    GDAL_HTTP_LOW_SPEED_TIME="60",
    GDAL_HTTP_LOW_SPEED_LIMIT="1000",
    GDAL_HTTP_USERAGENT="python",
    CPL_VSIL_CURL_NON_CACHED="/vsicurl/" + SWISS,
    GDAL_CACHEMAX=64 << 20,
)

SWISS_API = "https://api3.geo.admin.ch/rest/services/api/MapServer/identify"
SWISS_SETS = {
    "photo": "ch.swisstopo.swissimage-dop10",
    "dsm": "ch.swisstopo.swisssurface3d-raster",
    "dtm": "ch.swisstopo.swissalti3d",
}
IGN_WMS = "https://data.geopf.fr/wms-r"
IGN_WFS = "https://data.geopf.fr/wfs/ows"
IGN_HEIGHTS = "IGNF_LIDAR-HD_{}_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
IGN_FLIGHTS = [
    ("ORTHOIMAGERY.ORTHOPHOTOS.GRAPHE-MOSAIQUAGE:graphe_bdortho", "geom"),
    ("ORTHOIMAGERY.ORTHOPHOTOS.GRAPHE.2021-2023:graphe_bdortho", "st_snaptogrid"),
    ("ORTHOIMAGERY.ORTHOPHOTOS.GRAPHE.2016-2020:graphe_bdortho", "geom"),
]
COPERNICUS = "https://copernicus-dem-30m.s3.amazonaws.com"
NASADEM = "https://nasademeuwest.blob.core.windows.net/nasadem-cog/v001"
NASADEM_TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/nasadem"
TOKEN, TOKEN_LOCK = {}, threading.Lock()  # shared by the parallel scenes
GEOID = "https://cdn.proj.org"

SOURCE = {
    "ch": dict(
        epsg=2056,
        heights="LN02 (EPSG:5728)",
        geoid="ch_swisstopo_chgeo2004_ETRS89_LN02.tif",
        attribution="Source: Federal Office of Topography swisstopo",
        licence="https://www.swisstopo.admin.ch/en/terms-of-use-free-geodata-and-geoservices",
    ),
    "fr": dict(
        epsg=2154,
        heights="NGF-IGN69 (EPSG:5720)",
        geoid="fr_ign_RAF20.tif",
        attribution="Source: IGN - BD ORTHO and LiDAR HD",
        licence="Licence Ouverte / Open Licence 2.0 (Etalab), https://www.etalab.gouv.fr/licence-ouverte-open-licence",
    ),
}
CORSICA = {
    "heights": "NGF-IGN78 Corse (EPSG:5721)",
    "geoid": "fr_ign_RAC23.tif",
}  # its own system, mainland grid ends
DEM_ATTRIBUTION = (
    "Copernicus DEM GLO-30: © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 "
    "provided under COPERNICUS by the European Union and ESA; all rights reserved"
)
# https://data.lpdaac.earthdatacloud.nasa.gov/lp-prod-public/documents/NASADEM_User_Guide_V13.pdf
SRTM = {
    "product": "NASADEM_HGT v001, 1 arc-second (SRTM radar of February 2000, reprocessed by JPL)",
    "heights": "EGM96 (EPSG:5773), whole metres",
    "voids": "Filled by the producer with ASTER GDEM, ALOS PRISM AW3D30 and interpolation; no "
    "TanDEM-X or Copernicus data. The layer that marks filled cells (NUM) needs a NASA login, so "
    "the filled share of this scene is not known.",
    "attribution": "NASA JPL (2020), NASADEM Merged DEM Global 1 arc second V001, NASA LP DAAC, "
    "https://doi.org/10.5067/MEASURES/NASADEM/NASADEM_HGT.001, from Microsoft Planetary Computer",
    "licence": "NASA open data, no restrictions on use or redistribution, "
    "https://earthdata.nasa.gov/earth-observation-data/data-use-policy",
}


# ---------------------------------------------------------------- grids


def scene_grid(scene):
    """(transform, height, width) of the scene, centred on x, y."""
    n = scene["size_m"] / scene["pixel_m"]
    if abs(n - round(n)) > 1e-6:
        raise ValueError("size_m must be a whole number of pixels")
    half = scene["size_m"] / 2
    return (
        from_origin(scene["x"] - half, scene["y"] + half, scene["pixel_m"], scene["pixel_m"]),
        round(n),
        round(n),
    )


def grid_bounds(grid):
    t, h, w = grid
    return t.c, t.f + h * t.e, t.c + w * t.a, t.f


def with_file(path, options, action, tries=5):
    """action(open file). After an error the file is opened afresh: GDAL remembers failures."""
    for attempt in range(tries):
        try:
            with rasterio.open(path, **options) as src:
                return action(src)
        except rasterio.errors.RasterioIOError as error:
            if attempt == tries - 1 or "code: 404" in str(error):
                raise
            time.sleep(2 ** (attempt + 1))


def read_part(path, bounds, pixel):
    """Read `path` inside `bounds`, from the coarsest overview still twice as fine as `pixel`."""

    def choose(src):
        level = max(
            (i for i, f in enumerate(src.overviews(1)) if src.res[0] * f <= pixel / 2 + 1e-9),
            default=None,
        )
        # SWISSIMAGE from 2026 has near infrared as a fourth band
        return {} if level is None else {"overview_level": level}, [
            1,
            2,
            3,
        ] if src.count >= 3 else [1]

    def locate(src):
        window = from_bounds(*bounds, src.transform)
        c0, r0 = (
            max(0, math.floor(window.col_off + 1e-3)),
            max(0, math.floor(window.row_off + 1e-3)),
        )
        c1 = min(src.width, math.ceil(window.col_off + window.width - 1e-3))
        r1 = min(src.height, math.ceil(window.row_off + window.height - 1e-3))
        return c0, r0, c1, r1, src.window_transform(Window(c0, r0, 1, 1)), src.nodata

    options, bands = with_file(path, {}, choose)
    c0, r0, c1, r1, corner, nodata = with_file(path, options, locate)
    if c1 <= c0 or r1 <= r0:
        return None
    windows = [Window(c0, r, c1 - c0, min(STRIP, r1 - r)) for r in range(r0, r1, STRIP)]
    strips = [with_file(path, options, lambda src, w=w: src.read(bands, window=w)) for w in windows]
    return np.concatenate(strips, axis=1), corner, nodata


def stitch(parts):
    """Join neighbouring tiles on their own pixel grid before resampling, so no seam appears."""
    if len(parts) == 1:
        return parts[0]
    t, nodata = parts[0][1], parts[0][2]
    boxes = [grid_bounds((p[1], *p[0].shape[1:])) for p in parts]
    west, north = min(b[0] for b in boxes), max(b[3] for b in boxes)
    w, h = (
        round((max(b[2] for b in boxes) - west) / t.a),
        round((min(b[1] for b in boxes) - north) / t.e),
    )
    whole = np.full(
        (parts[0][0].shape[0], h, w), 0 if nodata is None else nodata, parts[0][0].dtype
    )
    for (data, _, _), box in zip(parts, boxes, strict=True):
        c, r = round((box[0] - west) / t.a), round((box[3] - north) / t.e)
        whole[:, r : r + data.shape[1], c : c + data.shape[2]] = data
    return whole, Affine(t.a, 0, west, 0, t.e, north), nodata


def to_grid(parts, crs, grid, how=Resampling.average):
    """Resample (array, transform, nodata) parts onto one grid. Returns (array, covered share)."""
    t, h, w = grid
    west, south, east, north = grid_bounds(grid)
    area = 0.0
    for data, part_t, _ in parts:
        pw, ps, pe, pn = grid_bounds((part_t, *data.shape[1:]))
        area += max(0, min(east, pe) - max(west, pw)) * max(0, min(north, pn) - max(south, ps))
    data, part_t, nodata = stitch(parts)
    empty = None if data.dtype == np.uint8 else NODATA
    out = np.full((data.shape[0], h, w), empty or 0, data.dtype)
    reproject(
        data,
        out,
        src_transform=part_t,
        src_crs=crs,
        dst_transform=t,
        dst_crs=crs,
        resampling=how,
        src_nodata=nodata,
        dst_nodata=empty,
    )
    return out, area / ((east - west) * (north - south))


# ---------------------------------------------------------------- sources


def http_get(url, tries=5):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(request, timeout=180) as reply:
                return reply.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if getattr(error, "code", 500) in (400, 401, 403, 404) or attempt == tries - 1:
                raise
            time.sleep(2 ** (attempt + 1))


def http_json(url, **query):
    return json.loads(http_get(url + "?" + urllib.parse.urlencode(query)))


def swiss_url(kind, filename):
    """Each file lives in a folder named after the first three parts of its name."""
    return f"{SWISS}/{SWISS_SETS[kind]}/{'_'.join(filename.split('_')[:3])}/{filename}"


def fetch_swiss(scene, grid):
    bounds = grid_bounds(grid)
    crs = f"EPSG:{SOURCE['ch']['epsg']}"
    layers, urls = {}, {}
    for kind in ("photo", "dsm", "dtm"):
        urls[kind] = [swiss_url(kind, f) for f in scene["files"][kind]]
        parts = [
            p
            for p in (read_part("/vsicurl/" + u, bounds, scene["pixel_m"]) for u in urls[kind])
            if p
        ]
        layers[kind], covered = to_grid(parts, crs, grid) if parts else (None, 0)
        if covered < 0.9999:
            raise ValueError(f"the listed {kind} files cover only {covered:.0%} of the scene")
    years = {k: sorted({int(f.split("_")[1]) for f in v}) for k, v in scene["files"].items()}
    # swisstopo publishes the year per tile and the day per flight strip, not which strip was used
    flights = set()
    for year in years["photo"]:
        found = http_json(
            SWISS_API,
            geometry=",".join(map(str, bounds)),
            geometryType="esriGeometryEnvelope",
            layers="all:ch.swisstopo.lubis-bildstreifen",
            tolerance=0,
            sr=2056,
            returnGeometry="false",
            mapExtent=",".join(map(str, bounds)),
            imageDisplay="500,500,96",
            timeInstant=year,
        )
        flights |= {
            "-".join((d[:4], d[4:6], d[6:8])) for d in (r["featureId"] for r in found["results"])
        }
    dates = {
        "photo_year": years["photo"],
        "photo_possible_flight_days": sorted(flights),
        "lidar_year": years["dsm"],
        "dtm_edition_year": years["dtm"],
    }
    return layers, urls, dates


def ign_map(layer, bounds, native, offset, bands):
    """Ask for exactly the server's own pixels (edges at k * native + offset)."""
    west, south = (math.floor((v - offset) / native + 1e-6) * native + offset for v in bounds[:2])
    east, north = (math.ceil((v - offset) / native - 1e-6) * native + offset for v in bounds[2:])
    w, h = round((east - west) / native), round((north - south) / native)
    if max(w, h) > 5010:
        raise ValueError("the IGN service allows at most 5010 pixels per side: use a smaller scene")
    url = (
        IGN_WMS
        + "?"
        + urllib.parse.urlencode(
            dict(
                SERVICE="WMS",
                VERSION="1.3.0",
                REQUEST="GetMap",
                LAYERS=layer,
                STYLES="",
                CRS="EPSG:2154",
                FORMAT="image/geotiff",
                BBOX=",".join(f"{v:.2f}" for v in (west, south, east, north)),
                WIDTH=w,
                HEIGHT=h,
            )
        )
    )
    with MemoryFile(http_get(url)) as memory, memory.open() as src:
        data = src.read()
    if data.shape != (bands, h, w):
        raise ValueError(f"{layer}: unexpected answer {data.shape}")
    return (data, from_origin(west, north, native, native), NODATA if bands == 1 else None), url


def ign_features(layer, bounds, geometry="geom"):
    west, south, east, north = bounds
    ring = f"{west} {south},{east} {south},{east} {north},{west} {north},{west} {south}"
    found = http_json(
        IGN_WFS,
        SERVICE="WFS",
        VERSION="2.0.0",
        REQUEST="GetFeature",
        TYPENAMES=layer,
        COUNT=200,
        OUTPUTFORMAT="application/json",
        CQL_FILTER=f"INTERSECTS({geometry},SRID=2154;POLYGON(({ring})))",
    )
    return [f["properties"] for f in found["features"]]


def source_of(scene):
    corsica = (
        scene["source"] == "fr" and scene["x"] > 1_120_000
    )  # the mainland ends near x = 1 082 000
    return SOURCE[scene["source"]] | (CORSICA if corsica else {})


def fetch_french(scene, grid):
    bounds = grid_bounds(grid)
    layers, urls = {}, {}
    wanted = {
        "photo": (f"ORTHOIMAGERY.ORTHOPHOTOS{scene['photo_year']}", 0.2, 0.0, 3),
        # LiDAR HD pixels are centred on whole half metres: their edges sit a quarter metre off
        "dsm": (IGN_HEIGHTS.format("MNS"), 0.5, 0.25, 1),
        "dtm": (IGN_HEIGHTS.format("MNT"), 0.5, 0.25, 1),
    }
    for kind, (layer, native, offset, bands) in wanted.items():
        part, url = ign_map(layer, bounds, native, offset, bands)
        layers[kind], _ = to_grid([part], "EPSG:2154", grid)
        urls[kind] = [url]
    blank = float((layers["photo"] == 255).all(axis=0).mean())
    if blank > 0.02:
        raise ValueError(
            f"{blank:.0%} of the photo is blank: no {scene['photo_year']} flight here?"
        )
    lidar = ign_features("IGNF_LIDAR-HD_METADONNEE:metadata", bounds)
    # flight days: the newest mosaic has its own layer, older ones sit in layers of several years
    photo = []
    for layer, geometry in IGN_FLIGHTS:
        photo = photo or [
            p for p in ign_features(layer, bounds, geometry) if p["pva"] == scene["photo_year"]
        ]

    def days(rows, key):
        return sorted({str(r[key]).rstrip("Z") for r in rows if r.get(key)})

    dates = {
        "photo_year": [scene["photo_year"]],
        "photo_flight_days": days(photo, "date_vol"),
        "lidar_first_day": days(lidar, "date_debut_acquisition"),
        "lidar_last_day": days(lidar, "date_fin_acquisition"),
        "lidar_edition": days(lidar, "date_edition"),
    }
    return layers, urls, dates


# ---------------------------------------------------------------- global models and height systems


def dem_tile_url(lon, lat):
    north, east = f"{'NS'[lat < 0]}{abs(lat):02d}", f"{'EW'[lon < 0]}{abs(lon):03d}"
    name = f"Copernicus_DSM_COG_10_{north}_00_{east}_00_DEM"
    return f"{COPERNICUS}/{name}/{name}.tif"


def srtm_tile_url(lon, lat):
    name = f"NASADEM_HGT_{'ns'[lat < 0]}{abs(lat):02d}{'ew'[lon < 0]}{abs(lon):03d}"
    return f"{NASADEM}/{name}.tif"


def srtm_path(url):
    """The tile with the token that the server wants. Tokens are free, anonymous and short-lived."""
    with TOKEN_LOCK:
        if TOKEN.get("until", 0) < time.time() + 300:
            answer = http_json(NASADEM_TOKEN)
            end = time.strptime(answer["msft:expiry"], "%Y-%m-%dT%H:%M:%SZ")
            TOKEN.update(text=answer["token"], until=calendar.timegm(end))
        return f"/vsicurl/{url}?{TOKEN['text']}"


def fetch_cells(bounds, crs, tile_url, tile_path):
    """Cells of a global model under `bounds` plus a margin, untouched, in their own grid."""
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds, densify_pts=21)
    first = tile_url(math.floor((west + east) / 2), math.floor((south + north) / 2))
    t = with_file(tile_path(first), {}, lambda src: src.transform)
    c0, c1 = math.floor((west - t.c) / t.a) - MARGIN, math.ceil((east - t.c) / t.a) + MARGIN
    r0, r1 = math.floor((north - t.f) / t.e) - MARGIN, math.ceil((south - t.f) / t.e) + MARGIN
    grid = t * Affine.translation(c0, r0), r1 - r0, c1 - c0
    w, s, e, n = grid_bounds(grid)
    # tiles reach half a cell beyond their whole-degree edges, hence the small shifts
    urls = [
        tile_url(lon, lat)
        for lat in range(math.floor(s - t.a), math.floor(n - t.a) + 1)
        for lon in range(math.floor(w + t.a), math.floor(e + t.a) + 1)
    ]
    parts = [p for p in (read_part(tile_path(u), (w, s, e, n), 0) for u in urls) if p]
    cells, covered = to_grid(parts, "EPSG:4326", grid, Resampling.nearest)
    # NASADEM tiles share their edge rows, so there the covered share alone could hide a gap
    if covered < 0.9999 or (cells == NODATA).any():
        raise ValueError(f"the tiles do not cover the scene: {', '.join(urls)}")
    return cells.astype("float32"), grid, urls


def fetch_dem(bounds, crs):
    return fetch_cells(bounds, crs, dem_tile_url, "/vsicurl/{}".format)


def fetch_srtm(bounds, crs):
    return fetch_cells(bounds, crs, srtm_tile_url, srtm_path)


def geoid_height(filename, lon, lat):
    """Bilinear geoid height from an official grid on the PROJ content server."""

    def corners(src):
        col, row = ~src.transform * (lon, lat)
        c, r = math.floor(col - 0.5), math.floor(row - 0.5)
        if not (0 <= c < src.width - 1 and 0 <= r < src.height - 1):
            raise ValueError(f"{filename} does not cover {lon:.2f}, {lat:.2f}")
        return col, row, c, r, src.read(1, window=Window(c, r, 2, 2)).astype(float)

    col, row, c, r, v = with_file(f"/vsicurl/{GEOID}/{filename}", {}, corners)
    fc, fr = col - 0.5 - c, row - 0.5 - r
    return float(
        (v[0, 0] * (1 - fc) + v[0, 1] * fc) * (1 - fr) + (v[1, 0] * (1 - fc) + v[1, 1] * fc) * fr
    )


def dem_check(layers, grid, crs, dem, dem_grid):
    """Average the lidar surface to the Copernicus cells and compare, on fully covered cells."""
    dsm, dtm = (
        np.where(layers[k][0] == NODATA, np.nan, layers[k][0]).astype("float32")
        for k in ("dsm", "dtm")
    )
    cells = {}
    for name, values in dict(
        surface=dsm, height=dsm - dtm, share=np.isfinite(dsm).astype("float32")
    ).items():
        out = np.full(dem_grid[1:], np.nan, "float32")
        reproject(
            values,
            out,
            src_transform=grid[0],
            src_crs=crs,
            dst_transform=dem_grid[0],
            dst_crs="EPSG:4326",
            resampling=Resampling.average,
            src_nodata=np.nan,
            dst_nodata=np.nan,
        )
        cells[name] = out
    # a cell on the scene edge averages only its inner part: keep cells with four filled neighbours
    inside = np.isfinite(cells["surface"]) & (cells["share"] > 0.99)
    full = inside.copy()
    for axis in (0, 1):
        for step in (1, -1):
            full &= np.roll(inside, step, axis)
    difference = (dem[0] - cells["surface"])[full]
    open_ground = np.abs(cells["height"][full]) < 0.5
    if full.sum() < 10:
        return {"cells": int(full.sum())}
    centred = difference - np.median(difference)
    return {
        "cells": int(full.sum()),
        "correlation": round(float(np.corrcoef(dem[0][full], cells["surface"][full])[0, 1]), 4),
        "dem_minus_dsm_median_m": round(float(np.median(difference)), 2),
        "dem_minus_dsm_rmse_m": round(float(np.sqrt(np.mean(difference**2))), 2),
        "rmse_after_removing_median_m": round(float(np.sqrt(np.mean(centred**2))), 2),
        "open_ground_cells": int(open_ground.sum()),
        "dem_minus_dsm_median_open_ground_m": round(float(np.median(difference[open_ground])), 2)
        if open_ground.sum() >= 10
        else None,
    }


def height_summary(layers, pixel):
    dsm, dtm = layers["dsm"][0], layers["dtm"][0]
    ok = (dsm != NODATA) & (dtm != NODATA)
    height = (dsm - dtm)[ok]
    step = max(1, round(10 / pixel))
    ground = np.where(dtm == NODATA, np.nan, dtm)[::step, ::step]
    slope = np.degrees(np.arctan(np.hypot(*np.gradient(ground, step * pixel))))
    return {
        "missing_share": round(float(1 - ok.mean()), 5),
        "ground_min_m": round(float(np.nanmin(ground)), 1),
        "ground_max_m": round(float(np.nanmax(ground)), 1),
        "mean_slope_deg": round(float(np.nanmean(slope)), 1),
        "share_above_2.5m": round(float((height > 2.5).mean()), 3),
        "height_p99.5_m": round(float(np.percentile(height, 99.5)), 1),
        "height_max_m": round(float(height.max()), 1),
        "share_below_minus_1m": round(float((height < -1).mean()), 5),
    }


# ---------------------------------------------------------------- writing


def write_tif(path, data, crs, t):
    photo = data.dtype == np.uint8
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        dtype=data.dtype,
        count=data.shape[0],
        height=data.shape[1],
        width=data.shape[2],
        crs=crs,
        transform=t,
        nodata=None if photo else NODATA,
        compress="deflate",
        zlevel=9,
        predictor=2 if photo else 3,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        **({"photometric": "RGB"} if photo else {}),
    ) as dst:
        dst.write(data)


def is_done(folder, scene):
    try:
        return json.loads((folder / "scene.json").read_text("utf-8"))["request"] == scene
    except (OSError, ValueError, KeyError):
        return False


def write_record(folder, record):
    part = folder / ".scene.json.part"
    part.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", "utf-8")
    os.replace(part, folder / "scene.json")


def pixel_hash(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def add_srtm(folder, scene):
    """Add srtm.tif to a finished scene and touch no other layer. False if it was there."""
    record = json.loads((folder / "scene.json").read_text("utf-8"))
    if "srtm" in record and (folder / "srtm.tif").exists():
        return False
    with rasterio.Env(**GDAL):
        crs = f"EPSG:{source_of(scene)['epsg']}"
        cells, grid, urls = fetch_srtm(grid_bounds(scene_grid(scene)), crs)
        write_tif(folder / ".srtm.tif.part", cells, "EPSG:4326", grid[0])
    os.replace(folder / ".srtm.tif.part", folder / "srtm.tif")
    today = time.strftime("%Y-%m-%d")
    about = SRTM | {"urls": urls, "sha256_of_pixels": pixel_hash(cells), "fetched": today}
    write_record(folder, record | {"srtm": about})
    return True


def fetch_layers(scene, out):
    """Fetch all but srtm.tif into a temporary folder and rename it when complete."""
    folder, part = out / scene["name"], out / f".{scene['name']}.part"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    source = source_of(scene)
    crs, grid = f"EPSG:{source['epsg']}", scene_grid(scene)
    with rasterio.Env(**GDAL):
        layers, urls, dates = (fetch_swiss if scene["source"] == "ch" else fetch_french)(
            scene, grid
        )
        for kind in ("dsm", "dtm"):
            data = layers[kind]
            if (
                not np.isfinite(data).all()
                or data.max() > 5000
                or data[data != NODATA].min(initial=0) < -100
            ):
                raise ValueError(f"{kind}: impossible heights")
            layers[kind] = np.where(data == NODATA, NODATA, np.round(data / STEP) * STEP).astype(
                "float32"
            )
        dem, dem_grid, dem_urls = fetch_dem(grid_bounds(grid), crs)
        (lon,), (lat,) = transform(crs, "EPSG:4326", [scene["x"]], [scene["y"]])
        shift = geoid_height(source["geoid"], lon, lat) - geoid_height(
            "us_nga_egm08_25.tif", lon, lat
        )
        quality = height_summary(layers, scene["pixel_m"])
        quality["dem_check"] = dem_check(layers, grid, crs, dem, dem_grid)
        for kind, data in layers.items():
            write_tif(part / f"{kind}.tif", data, crs, grid[0])
        write_tif(part / "dem.tif", dem, "EPSG:4326", dem_grid[0])
    layers["dem"] = dem
    record = {
        "request": scene,
        "lon_lat": [round(lon, 6), round(lat, 6)],
        "dates": dates,
        "height_system": {
            "dsm_dtm": source["heights"],
            "dem": "EGM2008 (EPSG:3855)",
            "egm2008_minus_national_predicted_m": round(shift, 3),
            "note": "Nothing was shifted. EGM2008 height = dsm + predicted difference.",
        },
        "quality": quality,
        "attribution": [source["attribution"], DEM_ATTRIBUTION],
        "licence": source["licence"],
        "urls": {**urls, "dem": dem_urls},
        "sha256_of_pixels": {k: pixel_hash(v) for k, v in layers.items()},
        "fetched": time.strftime("%Y-%m-%d"),
    }
    write_record(part, record)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(part, folder)


def fetch_scene(scene, out):
    """Fetch what is missing of one scene and return a short message."""
    folder, start = out / scene["name"], time.time()
    new = not is_done(folder, scene)
    if new:
        fetch_layers(scene, out)
    if not add_srtm(folder, scene) and not new:
        return "already there"
    size = sum(f.stat().st_size for f in folder.iterdir()) / 1e6
    return f"{f'{size:.1f} MB' if new else 'srtm.tif added'} in {time.time() - start:.0f} s"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", type=Path, nargs="+", default=LISTS, help="JSON lists of scenes")
    parser.add_argument("--out", type=Path, default=Path("data/scenes"))
    parser.add_argument("--only", help="fetch only scenes whose name contains this text")
    parser.add_argument(
        "--workers", type=int, default=3, choices=range(1, 5), help="parallel scenes (default 3)"
    )
    args = parser.parse_args(argv)
    # arrays are passed with their transforms, so this rasterio warning has no meaning here
    warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
    scenes = [
        s
        for path in args.list
        for s in json.loads(path.read_text("utf-8"))
        if not args.only or args.only in s["name"]
    ]
    if len({s["name"] for s in scenes}) != len(scenes):
        sys.exit("scene names must be unique")
    failed = 0

    def run(scene):
        try:
            return scene, fetch_scene(scene, args.out), None
        except Exception as error:  # one broken scene must not stop the others
            return scene, None, error

    with ThreadPoolExecutor(args.workers) as pool:
        for i, (scene, message, error) in enumerate(pool.map(run, scenes), 1):
            failed += error is not None
            message = message or f"FAILED {type(error).__name__}: {error}"
            print(f"[{i}/{len(scenes)}] {scene['name']}: {message}", flush=True)
    if failed:
        sys.exit(
            f"{failed} of {len(scenes)} scenes failed. Run the command again to retry only those."
        )


if __name__ == "__main__":
    main()
