# Swiss scenes first (light), then S3 against S2 with three seeds each. Rerun to resume; finished parts are skipped.
cd ~/Downloads/DepthWizard-SIH2026/code; W=~/Downloads/DepthWizard-SIH2026/models/pretrained; R=~/Downloads/DepthWizard-SIH2026/models; PY=$HOME/Downloads/DepthWizard-SIH2026/tools/python/bin/python
echo "== Swiss scenes $(date +%H:%M)"; $PY -m scripts.fetch_scenes --list splits/scenes_ch.json --workers 2 2>&1 | tail -3
T="$HOME/Downloads/DepthWizard-SIH2026/tools/heavy $PY -m scripts.train --steps 1500 --validate-every 500 --data data/screen --network depth-anything --pretrained $W/Depth-Anything-V2-Small-hf --pieces 2"
run() { n=$1; shift; [ -f $R/$n/model.safetensors ] && return; echo "== $n $(date +%H:%M)"; $=T --out $R/$n "$@" 2>&1 | grep -v -i "warn\|Loading weights"; }
run S3 --delta 10
run S2_seed1 --seed 1
run S3_seed1 --delta 10 --seed 1
run S2_seed2 --seed 2
run S3_seed2 --delta 10 --seed 2
echo "queue 2 done $(date +%H:%M)"
