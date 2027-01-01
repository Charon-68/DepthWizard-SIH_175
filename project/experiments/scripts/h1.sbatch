#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# H1: as D4, with two districts of Hong Kong (h1_tiles.sh first). Sent from ~/depthwizard with -J H1
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
bash code/cluster/train.sbatch --data ../data/training_hk --network da3-mono-large --pretrained ../models/da3-mono-large "$@"
cd code
M="../final/models/final/model.safetensors ../runs/D4/model.safetensors ../runs/D4b/model.safetensors ../runs/$SLURM_JOB_NAME/model.safetensors"
python -m scripts.evaluate --split val --data ../data/dfc2023/delhi_open --out ../runs/$SLURM_JOB_NAME/delhi.json $M
echo H1 FINISHED
