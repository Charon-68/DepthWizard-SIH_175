# Waits for the charger. Then: scores at larger pixels, final training (V2), confirming seeds.
cd ~/Downloads/DepthWizard-SIH2026/code; W=~/Downloads/DepthWizard-SIH2026/models/pretrained; R=~/Downloads/DepthWizard-SIH2026/models; PY=$HOME/Downloads/DepthWizard-SIH2026/tools/python/bin/python
until pmset -g batt | grep -q "AC Power"; do sleep 20; done
echo "charger in $(date +%H:%M)"; caffeinate -i -w $$ &   # stay awake only while this script works
[ -f ~/Downloads/DepthWizard-SIH2026/experiments/scores/scales_val_S4.json ] || zsh ~/Downloads/DepthWizard-SIH2026/experiments/scripts/scales.sh S4
T="$HOME/Downloads/DepthWizard-SIH2026/tools/heavy $PY -m scripts.train --network depth-anything --pretrained $W/Depth-Anything-V2-Small-hf --pieces 2"
run() { n=$1; shift; [ -f $R/$n/model.safetensors ] && return; echo "== $n $(date +%H:%M)"; $=T --out $R/$n "$@" 2>&1 | grep -v -i "warn\|Loading weights"; }
run V2 --data data/gamus_v2 --steps 4000 --validate-every 1000
run V2 --data data/gamus_v2 --steps 4000 --validate-every 1000
echo "queue 5 done $(date +%H:%M)"
