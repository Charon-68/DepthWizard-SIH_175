import json
from pathlib import Path
import numpy as np, rasterio
from rasterio.warp import transform
from src.datum import shift
from src.photo import read_photo
from src.pipeline import find_elevation
from src.terrain import on_photo_grid
I=Path("/private/tmp/claude-501/s/189822840758/scratchpad/ice"); O=Path("outputs/check/imphal_all")
with rasterio.open(O/"height_above_ground.tif") as f: a=f.read(1); a=np.where(a==f.nodata,np.nan,a); t,crs=f.transform,f.crs
photo=read_photo("/private/tmp/claude-501/s/189822840758/scratchpad/india/imphal_all.tif")
cop=on_photo_grid(find_elevation(photo,"copernicus",Path.home()/".cache/depthwizard"),photo); a[~photo.valid]=np.nan
tracks=[]
for f in sorted((I/"atl03").glob("*.json")):
    for part in json.load(open(f)):
        P={q["name"]:np.array(q["data"]) for q in part["series"] if q["photon_count"]}
        sig=[P[k] for k in ("Low","Medium","High") if k in P]
        if not sig or "High" not in P or len(P["High"])<300: continue
        lat,lon,h=np.concatenate(sig).T; h=h+shift("wgs84","egm2008",lon,lat)
        x,y=map(np.array,transform("EPSG:4326",crs,lon,lat)); c,r=~t*(x,y)
        ok=(r>=40)&(c>=40)&(r<a.shape[0]-40)&(c<a.shape[1]-40); r,c,h=r[ok],c[ok],h[ok]
        ok=np.isfinite(a[r.astype(int),c.astype(int)])&(abs(h-cop[r.astype(int),c.astype(int)])<30); r,c,h=r[ok],c[ok],h[ok]
        if len(h)<300: continue
        # laser ground: the 15th percentile of signal photons within 30 m along the track
        o=np.argsort(r); r,c,h=r[o],c[o],h[o]
        lo,hi=np.searchsorted(r,r-60),np.searchsorted(r,r+60)
        g=np.array([np.percentile(h[i:j],15) if j-i>15 else np.nan for i,j in zip(lo,hi)])
        noise=len(P["Noise"])/1000
        tracks.append((f.stem,part["beam_name"],r,c,h-g,noise)); print(f.stem,part["beam_name"],len(h),"noise photons",round(noise),"thousand")
def cells(dr=0,dc=0):
    out=[]
    for d,b,r,c,z,_ in tracks:
        ok=np.isfinite(z); r2,c2=(r[ok]+dr).astype(int),(c[ok]+dc).astype(int); z2=z[ok]; h=a[r2,c2]; key=r2//10  # 5 m
        for k in np.unique(key):
            i=key==k
            if i.sum()>=5: out.append((np.percentile(z2[i],90),np.median(z2[i]),np.nanmedian(h[i]),np.nanmin(h[i]),np.nanmax(h[i])))
    return np.array(out)
best=max(((np.corrcoef(*(v:=cells(dr,dc))[np.isfinite(v).all(1)][:,[0,2]].T)[0,1],dr/2,dc/2) for dr in range(-32,33,8) for dc in range(-32,33,8)))
v=cells(); v=v[np.isfinite(v).all(1)]; print("cells",len(v),"correlation without shift",np.corrcoef(v[:,0],v[:,2])[0,1].round(3),"best (corr, metres south, metres east)",np.round(best,3))
for name,w in (("no shift",v),("best shift",cells(int(best[1]*2),int(best[2]*2)))):
    w=w[np.isfinite(w).all(1)]; print(name)
    for lo,hi in ((-1,.5),(.5,2),(2,4),(4,6),(6,8),(8,12),(12,40)):
        q=w[(w[:,2]>=lo)&(w[:,2]<hi)]; 
        if len(q)>10: print(f"  S4 says {lo:4} to {hi:4} m: {len(q):5} cells, S4 {np.median(q[:,2]):5.1f}   laser top {np.percentile(q[:,0],[25,50,75]).round(1)}   laser middle {np.median(q[:,1]):5.1f}")
