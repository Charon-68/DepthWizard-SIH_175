import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from rasterio.warp import transform
from src.datum import shift
from src.height_model import HeightModel,pick_device
from src.laser_points import pieces,read_beams
from src.photo import read_photo
S=Path(sys.argv[1]); ph=read_photo(S/"kochi_632-1110.tif"); m=HeightModel.load(Path("../models/S4/model.safetensors"),pick_device())
a=m.look(torch.from_numpy(ph.rgb).permute(2,0,1),ph.pixel)["height"].numpy()
rows=[]
C={"Noise":"#e80","Buffer":"#e80","Low":"#08f","Medium":"#444","High":"#000"}
for f in sorted((S/"atl03").glob("*.json")):
    for part in json.loads(f.read_text()):
        im=Image.new("RGB",(2000,190),"white"); d=ImageDraw.Draw(im); n=0; keep=None
        for q in part["series"]:
            if not q["data"]: continue
            lat,lon,h=np.array(q["data"]).T; h=h+shift("wgs84","egm2008",lon,lat); x,y=map(np.array,transform("EPSG:4326",ph.crs,lon,lat)); c,r=~ph.transform@(x,y)
            ok=(r>=0)&(r<2000)&(c>=0)&(c<2000)&(h>-6)&(h<28)
            if q["name"]=="High": n=ok.sum(); keep=np.polyfit(r[ok],c[ok],1) if n>100 else None
            for rr,z in zip(r[ok],h[ok]): d.ellipse((rr-1.3,150-z*5-1.3,rr+1.3,150-z*5+1.3),fill=C.get(q["name"],"#f0f"))
        if keep is None: continue
        rr=np.arange(2000); cc=np.clip(np.polyval(keep,rr).astype(int),20,1979)
        d.line([(int(i),150-5*(0.8+float(a[i,j]))) for i,j in zip(rr,cc)],fill="#d00")
        fine=pieces([b for b in read_beams(f)],ph)
        for p in fine:
            if abs(np.polyval(keep,p.rows.mean())-p.columns.mean())<8: d.rectangle((p.rows.min(),180,p.rows.max(),187),fill="#080" if not p.raised else "#a0a")
        d.text((3,2),f"{f.stem} {part['beam_name']}  black sure, blue low, orange noise; red S4; green bar: used piece","black")
        strip=np.stack([ph.rgb[i,cc[i]-15:cc[i]+15] for i in rr],1); rows+=[(n,np.concatenate([np.array(im),strip]))]
rows.sort(key=lambda t:-t[0]); print(len(rows)); Image.fromarray(np.concatenate([r for _,r in rows[:5]])).save(S/"lines.png")
