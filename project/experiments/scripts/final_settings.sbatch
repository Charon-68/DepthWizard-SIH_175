#!/bin/bash
#SBATCH --job-name=dw-settings
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
# The open settings with the final network C10x: joining, mirrored looks, coarsest pixel. Open places
# only. The rule is in docs/EXPERIMENTS.md. Sent from ~/depthwizard
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd final/code
model=../../runs/C10x/model.safetensors
for run in "C10x" "C10x_flips --flips"; do
    set -- $run; name=$1; shift
    python -W ignore ../experiments/scripts/join_cache.py $model $name swiss imphal kerala "$@" | tail -1
    echo "== $name"; python -W ignore ../experiments/scripts/join_try.py $name
done
python -m scripts.evaluate_scenes $model --scenes data/scenes --also-at 1 2.5 5 7.5 10 --out ../../runs/C10x/coarser.json
echo SETTINGS FINISHED
