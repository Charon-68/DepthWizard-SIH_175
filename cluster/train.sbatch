#!/bin/bash
# One training run with the settings that all runs share, then its scores. If the time runs out,
# send the same line again: it goes on where it stopped.
#   sbatch -J C1 code/cluster/train.sbatch --network depth-anything \
#          --pretrained ../models/depth-anything-v2-small --steps 9000
# from the folder that holds code/, venv/, data/ and models/. The name after -J names the run.
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=logs/%x-%j.out
. venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd code
git log --oneline -1
RUN=../runs/$SLURM_JOB_NAME
# American aerial, Swiss, satellite and German photos: each group as often as the others.
python -m scripts.train --data ../data/training --out $RUN --workers 14 --minutes 600 \
    --shares DC=1,NYC=1,PHL=1,CH=3,ARG=1,JAX=1,OMA=1,NRW=3 --coarsest 8 "$@" &
training=$!
trap 'kill -TERM $training' TERM  # the program then saves its state and ends
wait $training; ended=$?
while kill -0 $training 2> /dev/null; do wait $training; ended=$?; done
[ $ended = 0 ] || exit $ended
python -m scripts.evaluate_scenes $RUN/model.safetensors --scenes ../data/scenes --out $RUN/scenes.json
echo RUN FINISHED
