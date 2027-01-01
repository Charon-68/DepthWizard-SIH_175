#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# The 36 closed photos of New Delhi, scored ONCE with version 2.0 and D4. Sent from ~/depthwizard with -J delhi-closed
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
T=data/dfc2023/delhi_closed
OUT=final/scores_delhi/closed.json
[ ! -e $OUT ] && [ ! -e $T ]      # never a second time
sha256sum final/models/final/model.safetensors runs/D4/model.safetensors
(cd code && python -m scripts.dfc_to_tiles ../data/dfc2023/rgb_dsm.zip --out ../$T --city NewDelhi)
for k in images heights classes; do mv $T/$k/closed $T/$k/test; done   # the scoring program knows this name only
[ "$(ls $T/images/test | wc -l)" = 36 ] && [ "$(ls $T/images/train | wc -l)" = 59 ]
cd code
M="../final/models/final/model.safetensors ../runs/D4/model.safetensors"
python -m scripts.evaluate --split test --data ../$T --out ../$OUT $M
PYTHONPATH=. python ../final/experiments/scripts/delhi_outside.py ../$T test $M
echo DELHI CLOSED FINISHED
