"""Laser photons of all passes over the Imphal mosaic against our surface. Nothing is chosen with this."""
import json
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import transform
from src.datum import shift
from src.photo import read_photo
from src.pipeline import find_elevation
from src.terrain import on_photo_grid, smooth
I=Path("/private/tmp/claude-501/s/189822840758/scratchpad/ice"); O=Path("outputs/check/imphal_all")
def tif(n):
    with rasterio.open(O/n) as f: a=f.read(1); return np.where(a==f.nodata,np.nan,a), f.transform, f.crs
s,t,crs=tif("surface_with_buildings_and_trees.tif"); a,_,_=tif("height_above_ground.tif")
photo=read_photo("/private/tmp/claude-501/s/189822840758/scratchpad/india/imphal_all.tif")
cop=on_photo_grid(find_elevation(photo,"copernicus",Path.home()/".cache/depthwizard"),photo)
print(s.shape,cop.shape,photo.valid.shape)
wide=smooth(np.where(np.isfinite(s),a,np.nan),photo.pixel,30)
made={"Copernicus":cop,"S4 share 1":s,"S4 share .75":s+.25*wide,"S4 share .5":s+.5*wide}
rows={}
for f in sorted((I/"atl03").glob("*.json")):
    for part in json.load(open(f)):
        P=[np.array(q["data"]) for q in part["series"] if q["photon_count"] and q["name"] in ("Medium","High")]
        if not P: continue
        lat,lon,h=np.concatenate(P).T; h=h+shift("wgs84","egm2008",lon,lat)
        x,y=map(np.array,transform("EPSG:4326",crs,lon,lat)); c,r=(np.floor(v).astype(int) for v in ~t*(x,y))
        ok=(r>=0)&(c>=0)&(r<s.shape[0])&(c<s.shape[1]); r,c,z=r[ok],c[ok],h[ok]
        ok=np.isfinite(s[r,c]+cop[r,c])&(abs(z-cop[r,c])<40); r,c,z=r[ok],c[ok],z[ok]
        if len(z)<50: continue
        # one row per 10 m of track, so that bright fields do not count more than dark roofs
        cell=(r//20)*10000+c//20; key=np.unique(cell)
        for k in key:
            i=cell==k
            if i.sum()<3: continue
            open_=np.nanmax(a[r[i],c[i]])<1; tall=np.nanmin(a[r[i],c[i]])>2.5
            rows.setdefault((f.stem,part["beam_name"]),[]).append([np.median(z[i]),*[np.median(m[r[i],c[i]]) for m in made.values()],open_,tall])
def show(name,v):
    v=np.array(v,float); e=v[:,1:5]-v[:,:1]
    print(f"{name:24}{len(v):5}  "+"  ".join(f"{n}: {np.median(x):+.2f} RMSE {np.sqrt((x**2).mean()):.2f} MAE {abs(x).mean():.2f}" for n,x in zip(made,e.T)))
for k,v in rows.items(): show(" ".join(k),v)
A=np.concatenate([np.array(v,float) for v in rows.values()]); show("ALL",A); show("open by S4",A[A[:,5]==1]); show("tall by S4",A[A[:,6]==1])
np.save(I/"rows.npy",A)
