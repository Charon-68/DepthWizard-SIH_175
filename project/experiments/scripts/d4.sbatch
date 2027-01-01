#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# D4: as D3, with the heights of version 2.0 between the buildings. Sent from ~/depthwizard with -J D4
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
T=data/training_dfc_between
(cd code && python -m scripts.dfc_to_tiles ../data/dfc2023/rgb_dsm.zip --out ../data/dfc2023/tiles_between --open-only --between ../final/models/final/model.safetensors)
[ ! -e data/dfc2023/tiles_between/images/closed ]
for k in images heights classes; do
    mkdir -p $T/$k/train $T/$k/val
    for s in train val; do find $PWD/data/training/$k/$s/ -name "*.h5" -print0 | xargs -0 ln -sf -t $T/$k/$s; done
    find $PWD/data/dfc2023/tiles_between/$k/train -name "*.h5" -print0 | xargs -0 ln -sf -t $T/$k/train
done
echo "$(ls $T/images/train | wc -l) training and $(ls $T/images/val | wc -l) validation tiles"
bash code/cluster/train.sbatch --data ../$T --network da3-mono-large --pretrained ../models/da3-mono-large "$@"
cd code
M="../final/models/final/model.safetensors ../runs/$SLURM_JOB_NAME/model.safetensors"
python -m scripts.evaluate --split val --data ../data/dfc2023/delhi_open --out ../runs/$SLURM_JOB_NAME/delhi.json $M
PYTHONPATH=. python ../final/experiments/scripts/delhi_outside.py ../data/dfc2023/delhi_open val $M
echo D4 FINISHED
