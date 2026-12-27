"""
Squares of 1 km in Kerala under the lines of ICESat-2, by the rules in code/docs/EXPERIMENTS.md.

    PYTHONPATH=code python experiments/india_laser/kerala.py choose POINTS squares.json   # laser alone
    PYTHONPATH=code python kerala.py cut squares.json OUT oam.json                        # needs internet
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

from src.laser_points import pieces, read_beams
from src.photo import Photo

UTM, SIDE, MOST = CRS.from_epsg(32643), 1000, 40
PHOTOS = {"open": {"kochi": "DG-10300-100-76605700", "aluva": "DG-10500100-0F9DF200"},
          "closed": {"vembanad": "DG-10400100-395AD000", "kottayam": "DG-104-00100-39ABD200"}}
BORDER = 9.877  # degrees north: open above, closed below


def choose(folder, out):
    beams = [b for path in sorted(Path(folder).glob("*.json")) for b in read_beams(path)]
    cells = {}
    for beam in beams:
        sure = beam[beam[:, 3] > 0]
        if not len(sure):
            continue
        x, y = transform("EPSG:4326", UTM, sure[:, 0], sure[:, 1])
        for cell in set(zip((np.array(x) // SIDE).astype(int).tolist(), (np.array(y) // SIDE).astype(int).tolist())):
            cells[cell] = 0
    for east, north in cells:
        photo = Photo(np.zeros((1, 1, 3), np.uint8), np.ones((2000, 2000), bool), (.5, .5), UTM,
                      from_origin(east * SIDE, (north + 1) * SIDE, .5, .5))
        found = pieces(beams, photo)
        cells[east, north] = [len(found), sum(p.raised for p in found)]
    good = sorted((n, e, *k) for (e, n), k in cells.items() if k[0] >= 20)
    Path(out).write_text(json.dumps([dict(zip(("north", "east", "pieces", "raised"), g)) for g in good]))
    print(len(beams), "beams,", len(cells), "squares touched,", len(good), "with 20 pieces or more,",
          sum(g[2] for g in good), "pieces,", sum(g[3] for g in good), "raised")


def cut(squares, out, catalogue, part="open"):
    metas = json.loads(Path(catalogue).read_text())["results"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def one(square):
        east, north = square["east"] * SIDE, square["north"] * SIDE
        (_, _), (south_lat, north_lat) = transform(UTM, "EPSG:4326", [east, east], [north, north + SIDE])
        if (south_lat < BORDER) if part == "open" else (north_lat > BORDER):
            return square | {"photo": "other side of the border"}
        for place, title in PHOTOS[part].items():
            meta = next(m for m in metas if m["title"].startswith(title))
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT=40, GDAL_HTTP_MAX_RETRY=3), \
                    rasterio.open(meta["uuid"]) as file, \
                    WarpedVRT(file, crs=UTM, transform=from_origin(east, north + SIDE, .5, .5), width=2000,
                              height=2000, resampling=Resampling.bilinear) as turned:
                rgb = turned.read([1, 2, 3])
            if (rgb.max(0) == 0).mean() > .05:
                continue
            with rasterio.open(out / f"{place}_{square['east']}-{square['north']}.tif", "w", driver="GTiff", count=3,
                               height=2000, width=2000, dtype="uint8", crs=UTM, nodata=0,
                               transform=from_origin(east, north + SIDE, .5, .5), compress="deflate", predictor=2,
                               tiled=True, blockxsize=256, blockysize=256) as file:
                file.write(rgb)
            return square | {"photo": place}
        return square | {"photo": "none"}

    with ThreadPoolExecutor(6) as pool:
        made = list(pool.map(one, json.loads(Path(squares).read_text())))
    print({name: sum(m["photo"] == name for m in made) for name in {m["photo"] for m in made}})
    Path(squares).with_suffix(".made.json").write_text(json.dumps(made))


def thin(out, *leave_out):
    """Take the named squares out, then keep at most 40, evenly spread."""
    files = [path for path in sorted(Path(out).glob("*.tif"))]
    drop = {path for path in files if path.stem in leave_out}
    assert len(drop) == len(set(leave_out)), "a name is wrong"
    files = [path for path in files if path not in drop]
    if len(files) > MOST:
        keep = {files[i] for i in np.linspace(0, len(files) - 1, MOST).round().astype(int)}
        drop |= set(files) - keep
    for path in drop:
        path.unlink()
    print(len(drop), "taken away,", len(list(Path(out).glob("*.tif"))), "left")


def sheet(out, picture):
    from PIL import Image, ImageDraw
    files = sorted(Path(out).glob("*.tif"))
    page = Image.new("RGB", (12 * 160, -(-len(files) // 12) * 175))
    for i, path in enumerate(files):
        with rasterio.open(path) as file:
            small = Image.fromarray(file.read(out_shape=(3, 158, 158)).transpose(1, 2, 0))
        page.paste(small, (i % 12 * 160, i // 12 * 175 + 14))
        ImageDraw.Draw(page).text((i % 12 * 160 + 2, i // 12 * 175 + 1), path.stem, "white")
    page.save(picture)


{"choose": choose, "cut": cut, "thin": thin, "sheet": sheet}[sys.argv[1]](*sys.argv[2:])
