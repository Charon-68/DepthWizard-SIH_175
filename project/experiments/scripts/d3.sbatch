#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=logs/%x-%j.out
# D3: C10x with the building heights of DFC2023 added. Sent from ~/depthwizard with -J D3
set -e
. venv/bin/activate
T=data/training_dfc
(cd code && python -m scripts.dfc_to_tiles ../data/dfc2023/rgb_dsm.zip --out ../data/dfc2023/tiles --open-only)
[ ! -e data/dfc2023/tiles/images/closed ]
for k in images heights classes; do
    mkdir -p $T/$k/train $T/$k/val
    for s in train val; do find $PWD/data/training/$k/$s/ -name "*.h5" -print0 | xargs -0 ln -sf -t $T/$k/$s; done
    find $PWD/data/dfc2023/tiles/$k/train -name "*.h5" -print0 | xargs -0 ln -sf -t $T/$k/train
done
echo "$(ls $T/images/train | wc -l) training and $(ls $T/images/val | wc -l) validation tiles"
bash code/cluster/train.sbatch --data ../$T --network da3-mono-large --pretrained ../models/da3-mono-large "$@"
cd code
M="../final/models/final/model.safetensors ../runs/$SLURM_JOB_NAME/model.safetensors"
python -m scripts.evaluate --split val --data ../data/dfc2023/delhi_open --out ../runs/$SLURM_JOB_NAME/delhi.json $M
PYTHONPATH=. python ../final/experiments/scripts/delhi_outside.py ../data/dfc2023/delhi_open val $M
echo D3 FINISHED
