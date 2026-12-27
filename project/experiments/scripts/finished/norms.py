"""Typical gradient sizes in the first 40 steps, to choose a clip that only stops explosions."""
import os, sys, time, torch
from pathlib import Path
from torch.utils.data import DataLoader
sys.path.insert(0, os.getcwd())
from scripts.train import height_loss, learning_rate
from src.crops import RandomCrops
from src.networks import build, parameter_groups
W = Path.home() / "Downloads/DepthWizard-SIH2026/models/pretrained"
for name, pre, crop, plr in (("depth-anything", "Depth-Anything-V2-Small-hf", 252, 2e-5), ("resnet34", "resnet34.a1_in1k", 256, 1e-4)):
    for delta in (1.0, 10.0):
        torch.manual_seed(0)
        net = build(name, W / pre).to("mps").train()
        opt = torch.optim.AdamW(parameter_groups(net, 5e-4, plr), weight_decay=.01)
        norms, losses = [], []
        for b in DataLoader(RandomCrops("data/screen", crop, .5, 30 * 8, 0), 8):
            loss = height_loss(net(b["image"].to("mps")), b["height"].to("mps"), b["mask"].to("mps"), delta)
            opt.zero_grad(); loss.backward(); norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(), 1e9).item()); opt.step(); losses.append(loss.item())
        n = torch.tensor(norms); print(name, delta, "grad norm median %.1f max %.1f" % (n.median(), n.max()), "loss first/last5 %.2f %.2f" % (losses[0], sum(losses[-5:]) / 5), flush=True)
        del net, opt
