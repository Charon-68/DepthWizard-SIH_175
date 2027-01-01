#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# A look at ISRO's Cartosat-2S sample photos with version 2.0 and D4. Sent from ~/depthwizard with -J cartosat
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
PYTHONPATH=. python ../final/experiments/scripts/cartosat_look.py ../data/bhoonidhi/parts ../runs/cartosat \
    ../final/models/final/model.safetensors ../runs/D4/model.safetensors
