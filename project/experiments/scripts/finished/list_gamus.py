from huggingface_hub import HfApi
import json, collections
api=HfApi(); info=api.dataset_info("earthflow/GAMUS"); print("revision", info.sha, "| licence", (info.card_data or {}).get("license"))
out={}
for s in ("train","val","test"):
    for kind in ("images","heights","classes"):
        out[f"{kind}/{s}"]={i.path.split("/")[-1]:i.size for i in api.list_repo_tree("earthflow/GAMUS",f"{kind}/{s}",repo_type="dataset")}
    im=out[f"images/{s}"]; c=collections.Counter(n.split("_")[0] for n in im)
    tot=sum(sum(out[f"{k}/{s}"].values()) for k in ("images","heights","classes"))
    print(s,dict(c),f"{tot/1e9:.1f} GB total, per tile {tot/len(im)/1e6:.1f} MB")
json.dump({"revision":info.sha,**out},open("gamus_list.json","w"))
for s in ("train","val","test"):
    for c in ("DC","NYC","PHL"):
        ids=sorted(n.rsplit("_",1)[0] for n in out[f"images/{s}"] if n.startswith(c+"_"))
        if ids: print(s,c,len(ids),ids[:6],"...",ids[-3:])
for s in ("train","val","test"):
    for k in ("images","heights","classes"):
        for c in ("DC","NYC","PHL"):
            v=[z for n,z in out[f"{k}/{s}"].items() if n.startswith(c+"_")]
            if v: print(f"{k}/{s} {c}: mean {sum(v)/len(v)/1e6:.2f} MB", end=" | ")
print()
