# S5: like S4 but with a wide Huber loss (10 m). One change against S4.
cd ~/Downloads/DepthWizard-SIH2026/code; W=~/Downloads/DepthWizard-SIH2026/models/pretrained; R=~/Downloads/DepthWizard-SIH2026/models; PY=$HOME/Downloads/DepthWizard-SIH2026/tools/python/bin/python
T="$HOME/Downloads/DepthWizard-SIH2026/tools/heavy $PY -m scripts.train --steps 1500 --validate-every 500 --network depth-anything --pretrained $W/Depth-Anything-V2-Small-hf --pieces 2 --data data/screen_ch"
run() { n=$1; shift; [ -f $R/$n/model.safetensors ] && return; echo "== $n $(date +%H:%M)"; $=T --out $R/$n "$@" 2>&1 | grep -v -i "warn\|Loading weights"; }
run S5 --delta 10
echo "queue 4 done $(date +%H:%M)"
