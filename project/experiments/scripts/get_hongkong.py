"""
Fetch laser surface and ground of Hong Kong (CEDD 2020, 0.5 m) for whole photo tiles. Resumes.

    python get_hongkong.py FOLDER T11-NW-D [more photo tiles]

The server gives about 10 KB/s per connection and asks for at most four at once.
"""
import json
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://portal.csdi.gov.hk/server/rest/services/common/"
LASER, PHOTO = BASE + "cedd_rcd_1629267205233_87895/FeatureServer/", BASE + "landsd_rcd_1637306839277_11815/FeatureServer/0"


def ask(layer, **what):
    url = f"{layer}/query?" + urllib.parse.urlencode({"where": "1=1", "outFields": "*", "f": "json", **what})
    return json.load(urllib.request.urlopen(url, timeout=60))["features"]


def fetch(job):
    url, path = job
    for _ in range(12):
        if path.exists() and zipfile.is_zipfile(path):
            return f"{path.name} {path.stat().st_size}"
        subprocess.run(["curl", "-sSfL", "-C", "-", "--speed-limit", "500", "--speed-time", "60", "-o", str(path),
                        urllib.parse.quote(url, safe=":/")], check=False)
    return f"FAILED {path.name}"


out, jobs = Path(sys.argv[1]), []
for tile in sys.argv[2:]:
    found = ask(PHOTO, where=f"SHEETNO='{tile}'", outSR=2326)[0]
    xs, ys = zip(*found["geometry"]["rings"][0])
    box = f"{min(xs) + 10},{min(ys) + 10},{max(xs) - 10},{max(ys) - 10}"
    for layer, kind in ((0, "dtm"), (1, "dsm")):
        (out / tile / kind).mkdir(parents=True, exist_ok=True)
        sheets = ask(LASER + str(layer), geometry=box, geometryType="esriGeometryEnvelope", inSR=2326, returnGeometry="false")
        jobs += [(s["attributes"]["URL"], out / tile / kind / (s["attributes"]["TILE_NAME"] + ".zip")) for s in sheets]
print(len(jobs), "files", flush=True)
with ThreadPoolExecutor(4) as pool:
    for line in pool.map(fetch, jobs):
        print(line, flush=True)
print("HONGKONG FINISHED")
