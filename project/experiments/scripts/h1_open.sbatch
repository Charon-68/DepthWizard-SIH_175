#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Rule 1 of H1: two districts of Hong Kong that are not in the training. The sheets were chosen by lean and by the share measured
# (docs/EXPERIMENTS.md), before any network saw them. Sent from ~/depthwizard with -J H1open
set -e
. venv/bin/activate
export HF_HUB_OFFLINE=1
declare -A SHEETS
SHEETS[T7-NW-C]=$(ls data/hongkong/T7-NW-C/heights/val | cut -d_ -f2)
SHEETS[T11-SW-B]="11SW3B 11SW4B 11SW5A 11SW5B 11SW8D 11SW9A 11SW9C 11SW9D 11SW10D"
for d in T7-NW-C T11-SW-B; do
    T=data/hongkong_open/$d
    rm -rf $T
    for k in images heights classes; do
        mkdir -p $T/$k/train $T/$k/val
        ln -s $PWD/data/training_hk/$k/train/HK_* $T/$k/train/  # only for the guess "same height everywhere"
        for s in ${SHEETS[$d]}; do ln -s $PWD/data/hongkong/$d/$k/val/HK_${s}_* $T/$k/val/; done
    done
    echo "== $d: $(ls $T/images/val | wc -l) sheets"
done
cd code
mkdir -p ../runs/H1open
for d in T7-NW-C T11-SW-B; do
    echo "== $d"
    python -m scripts.evaluate --split val --data ../data/hongkong_open/$d --out ../runs/H1open/$d.json \
        ../final/models/final/model.safetensors ../runs/{D4,H1,D4b,H1b}/model.safetensors
done
echo H1OPEN FINISHED
