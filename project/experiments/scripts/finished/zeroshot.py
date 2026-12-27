"""How well does the untouched Depth Anything V2 Small already rank heights on validation tiles? (correlation per tile, by window size)"""
import sys,time,numpy as np,torch,glob,torch.nn.functional as F
sys.path.insert(0,"~/Downloads/DepthWizard-SIH2026/code")
from src.gamus_dataset import GamusHeightDataset; from src.crops import resample
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation; from safetensors.torch import load_file
d="~/Downloads/DepthWizard-SIH2026/models/pretrained/Depth-Anything-V2-Small-hf"; m=DepthAnythingForDepthEstimation.from_pretrained(d); m.to("mps").eval()
D=GamusHeightDataset("~/Downloads/DepthWizard-SIH2026/code/data/gamus_small",crop_size=None,split="val"); mean=torch.tensor([.485,.456,.406])[:,None,None]; std=torch.tensor([.229,.224,.225])[:,None,None]
for px in (0.33,0.5,0.8):
    n=round(1024*.33/px/14)*14; C={}; raw=[]
    for i in range(len(D)):
        s=D[i]; x=(resample(s["image"],(n,n))-mean)/std
        with torch.no_grad(): y=m(pixel_values=x[None].to("mps")).predicted_depth[None].float().cpu()
        y=F.interpolate(y,size=(1024,1024),mode="bilinear")[0]; k=s["mask"]; a,b=y[k].numpy(),s["height"][k].numpy(); raw+= [a.min(),np.median(a),a.max()]
        C.setdefault(s["sample_id"].split("_")[0],[]).append(np.corrcoef(a,b)[0,1])
    print(px,"m/px input",n,{c:round(float(np.mean(v)),2) for c,v in C.items()},"raw min/median/max",np.round(np.mean(np.reshape(raw,(-1,3)),0),2),flush=True)
