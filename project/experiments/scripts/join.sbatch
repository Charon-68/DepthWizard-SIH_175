#!/bin/bash
#SBATCH --job-name=dw-join
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Ways of joining photo and terrain, grey 2.5 m photos (an imitation of Cartosat) and mirrored looks,
# with the best network. Open places only. Sent from ~/depthwizard
. venv/bin/activate
cd show/code
for run in "C5b" "C5b_grey25 --grey --pixel 2.5" "C5b_25 --pixel 2.5" "C5b_grey --grey" "C5b_flips --flips"; do
    set -- $run; name=$1; shift
    places="swiss"; [ $name = C5b ] && places="swiss imphal kerala"; [ $name = C5b_flips ] && places="swiss imphal kerala"
    python -W ignore ../experiments/scripts/join_cache.py ../../runs/C5b/model.safetensors $name $places "$@" | tail -1
done
python -W ignore ../experiments/scripts/join_fit.py C5b
for name in C5b C5b_flips C5b_grey "C5b_25 2.5" "C5b_grey25 2.5"; do
    echo "== $name"; python -W ignore ../experiments/scripts/join_try.py $name
done
echo JOIN FINISHED
