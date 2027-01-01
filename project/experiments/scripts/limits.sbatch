#!/bin/bash
#SBATCH --job-name=dw-limits
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=logs/%x-%j.out
# Median error, LE90 and shares within 1, 2 and 5 m for version 2.0, validation places only.
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
git log -1 --format="code %h"
python -m scripts.evaluate_limits ../final/models/final/model.safetensors --split val --scenes ../data/scenes --data ../data/training --out ../final/limits.json
echo "ended $?"
echo LIMITS FINISHED
