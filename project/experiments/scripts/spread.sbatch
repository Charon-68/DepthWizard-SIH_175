#!/bin/bash
#SBATCH --job-name=dw-spread
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x-%j.out
# Is C11 as unsure as it is wrong, and are its heights those of C10x? Sent from ~/depthwizard
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd final/code
python -m scripts.evaluate_spread ../../runs/C11/model.safetensors --data ../../data/training --out ../../runs/C11/spread.json
python - <<P
import torch
from safetensors.torch import load_file
a, b = (load_file(f"../../runs/{n}/model.safetensors") for n in ("C10x", "C11"))
print("changed:", [k for k in a if not torch.equal(a[k], b[k])], "new:", [k for k in b if k not in a])
P
echo SPREAD FINISHED
