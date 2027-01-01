"""
Cut four places of 1.2 km from ISRO's Cartosat-2S sample photos of Bhubaneswar (16 May 2020), each three ways:
pan (grey, 0.6 m), colour (1.6 m), sharp (the colours of one with the detail of the other, 0.6 m).

    python ../experiments/scripts/cartosat_parts.py data/bhoonidhi OUT        (from code/)
"""
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import from_bounds

PLACES = {"city": (376320, 2244950), "station": (380930, 2245750), "forest_edge": (374500, 2248600), "river": (381850, 2248500)}
HALF = 600  # metres
source, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


def save(path, data, crs, transform):
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[2], height=data.shape[1], count=data.shape[0], dtype="uint16",
                       crs=crs, transform=transform, compress="deflate", predictor=2,
                       photometric="RGB" if data.shape[0] == 3 else "MINISBLACK") as file:
        file.write(data.round().clip(0, 65535).astype("uint16"))


def cut(path, x, y):
    with rasterio.open(path) as file:
        window = from_bounds(x - HALF, y - HALF, x + HALF, y + HALF, file.transform).round_offsets().round_lengths()
        return file.read(1, window=window).astype("float32"), file.window_transform(window), file.crs


for name, (x, y) in PLACES.items():
    pan, fine, crs = cut(f"zip://{source}/c2s_pan.zip!5132211/BAND.tif", x, y)
    bands = [cut(f"zip://{source}/c2s_mx.zip!5132611/BAND{band}.tif", x, y) for band in (3, 2, 1)]  # red, green, blue
    colour, coarse = np.stack([band[0] for band in bands]), bands[0][1]
    save(out / f"{name}_pan.tif", pan[None], crs, fine)
    save(out / f"{name}_colour.tif", colour, crs, coarse)
    large = np.zeros((3, *pan.shape), "float32")
    reproject(colour, large, src_transform=coarse, src_crs=crs, dst_transform=fine, dst_crs=crs, resampling=Resampling.cubic)
    blurred = np.zeros((1, *colour.shape[1:]), "float32")
    reproject(pan[None], blurred, src_transform=fine, src_crs=crs, dst_transform=coarse, dst_crs=crs, resampling=Resampling.average)
    smooth = np.zeros((1, *pan.shape), "float32")
    reproject(blurred, smooth, src_transform=coarse, src_crs=crs, dst_transform=fine, dst_crs=crs, resampling=Resampling.cubic)
    save(out / f"{name}_sharp.tif", large * pan / np.maximum(smooth[0], 1), crs, fine)
    print(name, pan.shape, colour.shape, f"empty {np.mean(pan == 0):.1%}", flush=True)
