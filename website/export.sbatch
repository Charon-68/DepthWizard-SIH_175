#!/bin/bash
# Computes the scenes of the website on the cluster, where the largest network is quick.
#   sbatch code/website/export.sbatch       from the folder that holds code/, data/ and website/
#SBATCH --job-name=dw-show
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=00:25:00
#SBATCH --output=code/log/%x-%j.out
. ../venv/bin/activate
export HF_HUB_OFFLINE=1
cd code
python -m website.export --model ../../runs/C5b/model.safetensors && echo SCENES DONE
