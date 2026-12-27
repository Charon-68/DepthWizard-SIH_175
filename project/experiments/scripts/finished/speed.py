import json, time, os, tempfile, h5py, numpy as np
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download
L=json.load(open("gamus_list.json")); tiles=["NYC_24000","NYC_26000","PHL_1000","PHL_2000","DC_40_30","DC_50_40"]
have={n.rsplit("_",1)[0]:n for n in L["images/train"]}; import bisect
keys=sorted(have); tiles=[keys[bisect.bisect_left(keys,t)] for t in tiles]
with tempfile.TemporaryDirectory(dir=".") as t:
    files=[f for k in tiles for f in (f"images/train/{have[k]}",f"heights/train/{k}_AGL.h5",f"classes/train/{k}_CLS.h5")]
    s=time.time()
    with ThreadPoolExecutor(8) as p: paths=list(p.map(lambda f: hf_hub_download("earthflow/GAMUS",f,repo_type="dataset",revision=L["revision"],local_dir=t),files))
    d=time.time()-s; mb=sum(os.path.getsize(p) for p in paths)/1e6; print(f"{mb:.0f} MB in {d:.0f} s = {mb/d:.1f} MB/s")
    for k in tiles:
        a=h5py.File(f"{t}/images/train/{have[k]}")["image"][:]; h=h5py.File(f"{t}/heights/train/{k}_AGL.h5")["image"][:]; c=h5py.File(f"{t}/classes/train/{k}_CLS.h5")["image"][:]
        q=np.round(np.nan_to_num(h,nan=-5)*50).clip(-32768,32767).astype(np.int16)  # 2 cm
        out=[]
        for name,x in (("rgb",a),("h",q),("c",c.astype(np.uint8))):
            f=f"{t}/x.h5"; 
            s=time.time()
            with h5py.File(f,"w") as g: g.create_dataset("image",data=x,chunks=(256,256)+x.shape[2:],compression="gzip",compression_opts=4,shuffle=True)
            w=time.time()-s; s=time.time()
            with h5py.File(f) as g: g["image"][100:356,300:556]
            out.append(f"{name} {os.path.getsize(f)/1e6:.2f} MB (crop read {1e3*(time.time()-s):.0f} ms)")
        print(k,a.shape,h.dtype,c.dtype,"height",round(float(np.nanmin(h)),1),round(float(np.nanmax(h)),1),"|"," ".join(out))
