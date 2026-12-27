import time, torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
api=HfApi()
for repo in ("depth-anything/Depth-Anything-V2-Small-hf","timm/resnet34.a1_in1k","timm/convnext_nano.in12k_ft_in1k"):
    i=api.model_info(repo, files_metadata=True)
    print(repo, i.sha, (i.card_data or {}).get("license"), [(s.rfilename, s.size) for s in i.siblings if s.rfilename.endswith(("safetensors","json"))])
    t=time.time()
    for f in ("model.safetensors","config.json"): p=hf_hub_download(repo,f,revision=i.sha,local_dir=f"weights/{repo.split('/')[1]}")
    print("  ",p,f"{time.time()-t:.0f}s",flush=True)
