#!/bin/bash
#SBATCH --job-name=dw-delhi
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# How good are version 1, S4 and version 2.0 on buildings in New Delhi? The open parts only.
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
git log -1 --format="code %h"
ls ../data/dfc2023/delhi_open/images
for split in val train; do
    python -m scripts.evaluate --split $split --data ../data/dfc2023/delhi_open --out ../final/scores_delhi/$split.json \
        ../final/models/v1.safetensors ../final/models/S4/model.safetensors ../final/models/final/model.safetensors
    echo "ended $?"
done
echo DELHI FINISHED
