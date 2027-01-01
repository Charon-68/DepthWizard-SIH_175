#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x-%j.out
# Colours of raw satellite photos and the size of the windows. Sent from ~/depthwizard with -J colours
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
PYTHONPATH=. python ../final/experiments/scripts/colours_and_windows.py ../data/scenes ../runs/colours_and_windows.json \
    ../final/models/final/model.safetensors ../runs/D4/model.safetensors
