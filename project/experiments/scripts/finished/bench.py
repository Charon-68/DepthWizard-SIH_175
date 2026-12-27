"""Seconds per training step and memory of candidate networks on this Mac (random data)."""
import sys, time, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, "~/Downloads/DepthWizard-SIH2026/code")
from src.model import HeightUNet
import timm
from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation
from safetensors.torch import load_file

def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(8, o), nn.ReLU(True))
class EncUNet(nn.Module):
    def __init__(s, name, widths=(192, 128, 64, 48, 32)):
        super().__init__(); s.enc = timm.create_model(name, features_only=True)
        ch = s.enc.feature_info.channels()[::-1]; s.up = nn.ModuleList(); c = ch[0]
        for k, w in enumerate(widths[:len(ch)]): s.up.append(block(c + (ch[k+1] if k+1 < len(ch) else 0), w)); c = w
        s.red = s.enc.feature_info.reduction()[::-1]; s.head = nn.Conv2d(c, 1, 3, padding=1)
    def forward(s, x):
        f = s.enc(x)[::-1]; y = f[0]
        for k, b in enumerate(s.up):
            skip = f[k+1] if k+1 < len(f) else None
            y = F.interpolate(y, scale_factor=2, mode="nearest") if skip is None else F.interpolate(y, size=skip.shape[-2:], mode="nearest")
            y = b(y if skip is None else torch.cat([y, skip], 1))
        return F.interpolate(s.head(y), size=x.shape[-2:], mode="bilinear")
class DA(nn.Module):
    def __init__(s):
        super().__init__(); d = "weights/Depth-Anything-V2-Small-hf"
        s.net = DepthAnythingForDepthEstimation(DepthAnythingConfig.from_pretrained(d)); print("   weights:", s.net.load_state_dict(load_file(d + "/model.safetensors"), strict=False))
    def forward(s, x): return s.net(pixel_values=x).predicted_depth[:, None]

dev = torch.device("mps")
for name, make, size, batch in (("small U-Net", lambda: HeightUNet(16), 256, 8), ("ResNet-34 U-Net", lambda: EncUNet("resnet34"), 256, 8), ("ConvNeXt-Nano U-Net", lambda: EncUNet("convnext_nano"), 256, 8),
                                ("Depth Anything V2 S", DA, 252, 8), ("Depth Anything V2 S", DA, 392, 4)):
    m = make().to(dev).train(); o = torch.optim.AdamW(m.parameters(), 1e-4); x = torch.rand(batch, 3, size, size, device=dev); y = torch.rand(batch, 1, size, size, device=dev) * 20
    ts = []
    for i in range(9):
        t = time.time(); l = F.smooth_l1_loss(m(x), y); o.zero_grad(); l.backward(); o.step(); l.item(); torch.mps.synchronize(); ts.append(time.time() - t)
        if sum(ts) > 14: break
    s = sorted(ts[2:] or ts)[len(ts[2:] or ts) // 2]
    print(f"{name:22} {sum(p.numel() for p in m.parameters())/1e6:5.1f}M  {batch}x{size}px  first {ts[0]:.2f}s  step {s:.3f}s  {batch*size*size/1e6/s:.2f} MP/s  {batch/s:.1f} crops/s  steps/h {3600/s:.0f}  mps {torch.mps.driver_allocated_memory()/1e9:.2f} GB", flush=True)
    del m, o, x, y, l; torch.mps.empty_cache()
