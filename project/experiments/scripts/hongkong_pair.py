"""Lay two pieces of a Hong Kong photo next to the laser heights, with the edges of the heights in red. Run from ~/depthwizard on Prajna."""
import glob, zipfile, numpy as np, rasterio
from rasterio.windows import from_bounds
from PIL import Image
R="raw/hongkong/T11-NW-D"
z=zipfile.ZipFile(f"{R}/photo.zip"); f=[n for n in z.namelist() if n.lower().endswith(".tif")][0]
print([(i.filename,i.file_size) for i in z.infolist()]); print([z.read(n).split() for n in z.namelist() if n.endswith(".tfw")])
rows=[]
with rasterio.open(f"zip://{R}/photo.zip!{f}") as p:
    print(p.shape,p.count,p.crs,p.transform[:6],p.bounds,p.compression)
    for s in ("11NW19D","11NW20B"):
        g={}
        for k in ("dsm","dtm"):
            zz=f"{R}/{k}/{s}.zip"; n=[n for n in zipfile.ZipFile(zz).namelist() if n.lower().endswith(".tif")][0]
            with rasterio.open(f"zip://{zz}!{n}") as d: g[k]=d.read(1); b=d.bounds
        h=(g["dsm"]-g["dtm"])[200:900,300:1000]; l,t=b.left+150,b.top-100
        ph=p.read([1,2,3],window=from_bounds(l,t-350,l+350,t,p.transform),out_shape=(3,700,700)).transpose(1,2,0)
        print(s,"above ground",np.percentile(h,(1,50,90,99,100)).round(1))
        grey=np.repeat((h/80*255).clip(0,255).astype("uint8")[...,None],3,2)
        edge=(np.hypot(*np.gradient(h))>6); o=ph.copy(); o[edge]=(255,0,0)
        rows.append(np.hstack([ph,grey,o]))
Image.fromarray(np.vstack(rows)).save("look/hk_pair.jpg",quality=82)
