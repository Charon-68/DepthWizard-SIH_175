import json
from pathlib import Path
import numpy as np, rasterio
from PIL import Image, ImageDraw
from rasterio.warp import transform
from src.datum import shift
from src.photo import read_photo
from src.pipeline import find_elevation
from src.terrain import on_photo_grid
I=Path("/private/tmp/claude-501/s/189822840758/scratchpad/ice"); O=Path("outputs/check/imphal")
def tif(n):
    with rasterio.open(O/n) as f: return f.read(1), f.transform, f.crs
s,t,crs=tif("surface_with_buildings_and_trees.tif"); a,_,_=tif("height_above_ground.tif")
photo=read_photo("/private/tmp/claude-501/s/189822840758/scratchpad/india/imphal.tif")
cop=on_photo_grid(find_elevation(photo,"copernicus",Path.home()/".cache/depthwizard"),photo)
rows=[]
for part in json.load(open(I/"atl03/2020-02-14.json")):
    im=Image.new("RGB",(2000,420),"white"); d=ImageDraw.Draw(im); strip=Image.new("RGB",(2000,40))
    Y=lambda z: 400-(z-768)*12
    for q in part["series"]:
        if not q["photon_count"] or q["name"]=="Noise": continue
        lat,lon,h=np.array(q["data"]).T; h=h+shift("wgs84","egm2008",lon,lat)
        x,y=map(np.array,transform("EPSG:4326",crs,lon,lat)); c,r=~t*(x,y); ok=(r>=0)&(r<2000)&(c>=0)&(c<2000)
        for rr,z in zip(r[ok],h[ok]):
            d.ellipse((rr-1.5,Y(z)-1.5,rr+1.5,Y(z)+1.5),fill={"High":"black","Medium":"#555","Low":"#aaa","Buffer":"#ddd"}[q["name"]])
        if q["name"]=="Low": f=np.polyfit(r[ok],c[ok],1)
    rr=np.arange(2000); cc=np.clip(np.round(np.polyval(f,rr)).astype(int),0,1999); print(part["beam_name"],cc[[0,-1]])
    for m,col in ((cop,"#0a0"),(s,"#d00"),(s-a,"#f90")): d.line([(int(i),Y(float(z))) for i,z in zip(rr,m[rr,cc])],fill=col,width=2)
    p=np.stack([photo.rgb[i,np.clip(np.arange(cc[i]-20,cc[i]+20),0,1999)] for i in rr],1); p=p if p.dtype==np.uint8 else (p*255).astype(np.uint8)
    d.text((5,5),part["beam_name"]+"  black: laser, green: Copernicus, red: S4 surface, orange: S4 ground. 1 km across, line every 5 m","black")
    for z in range(770,803,5): d.line((0,Y(z),2000,Y(z)),fill="#eee"); d.text((1965,Y(z)-12),str(z),"#777")
    rows+=[im,Image.fromarray(p)]
out=Image.new("RGB",(2000,sum(r.height for r in rows)),"white"); y=0
for r in rows: out.paste(r,(0,y)); y+=r.height
out.save(I/"profile.png")
