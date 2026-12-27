cd ~/Downloads/DepthWizard-SIH2026/code
~/Downloads/DepthWizard-SIH2026/tools/heavy ~/Downloads/DepthWizard-SIH2026/tools/python/bin/python -W ignore -c "
import src.pipeline as p; p.COARSEST = 99
from scripts import evaluate_scenes as e
e.main(['--split','val','--also-at','1','2.5','5','10','--out','$HOME/Downloads/DepthWizard-SIH2026/experiments/scores/scales_val_$1.json','$HOME/Downloads/DepthWizard-SIH2026/models/$1/model.safetensors'])" 2>&1 | tr '\r' '\n' | grep -v "scenes$"
