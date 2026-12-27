# Screening runs, one after the other, each behind the shared lock. Rerun to resume.
cd ~/Downloads/DepthWizard-SIH2026/code; W=~/Downloads/DepthWizard-SIH2026/models/pretrained; R=~/Downloads/DepthWizard-SIH2026/models; T="$HOME/Downloads/DepthWizard-SIH2026/tools/heavy $HOME/Downloads/DepthWizard-SIH2026/tools/python/bin/python -m scripts.train --steps 1500 --validate-every 500 --data data/screen"
run() { n=$1; shift; [ -f $R/$n/model.safetensors ] && return; echo "== $n $(date +%H:%M)"; $=T --out $R/$n "$@" 2>&1 | grep -v -i "warn\|Loading weights"; }
run S2 --network depth-anything --pretrained $W/Depth-Anything-V2-Small-hf
run S1 --network resnet34 --pretrained $W/resnet34.a1_in1k --crop 256 --pretrained-lr 1e-4
run S0 --network unet --crop 256 --lr 1e-3
echo "queue 1 done $(date +%H:%M)"
