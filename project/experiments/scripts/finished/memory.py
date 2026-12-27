"""Time and memory of one training step: full against half precision. About a minute."""
import sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, ".")
from src.networks import build
from pathlib import Path
W = Path.home() / "Downloads/DepthWizard-SIH2026/models/pretrained/Depth-Anything-V2-Small-hf"
mode, batch, side, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), 14
torch.manual_seed(0)
net = build("depth-anything", W).to("mps").train()
opt = torch.optim.AdamW(net.parameters(), 1e-5)
x = torch.rand(batch, 3, side, side, device="mps"); y = 10 * torch.rand(batch, 1, side, side, device="mps")
scaler = torch.amp.GradScaler("mps", enabled=mode == "half")
times, losses = [], []
for i in range(steps):
    t = time.time()
    with torch.autocast("mps", dtype=torch.float16, enabled=mode == "half"):
        out = net(x)
    loss = F.huber_loss(out.float(), y)
    opt.zero_grad()
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 100.0)
    scaler.step(opt); scaler.update()
    losses.append(loss.item()); times.append(time.time() - t)
times = sorted(times[4:])
print(f"{mode} {batch}x{side}: median {1000*times[len(times)//2]:.0f} ms, driver {torch.mps.driver_allocated_memory()/1e9:.2f} GB, "
      f"in use {torch.mps.current_allocated_memory()/1e9:.2f} GB, loss {losses[0]:.4f} -> {losses[-1]:.4f}, norm {norm.item():.2f}, scale {scaler.get_scale():.0f}")
