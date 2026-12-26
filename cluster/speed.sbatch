#!/bin/bash
# C0: how many steps each network makes in a minute with the real tiles, reading included.
#   sbatch code/cluster/speed.sbatch depth-anything:depth-anything-v2-small:518:16 ...
# Each word is network:folder in models/:crop:batch.
#SBATCH --job-name=C0
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
. venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd code
git log --oneline -1
for word in "$@"; do
    IFS=: read -r network folder crop batch <<< "$word"
    OUT=../runs/C0-$SLURM_JOB_ID/$network-$crop-$batch
    # The clock includes the start of the reading processes, which would make fast networks look slow.
    # The last two parts both begin with a start, so it drops out of their difference.
    for stop in 100 200 500; do
        python -m scripts.train --data ../data/training --out $OUT --workers 14 \
            --shares DC=1,NYC=1,PHL=1,CH=3,ARG=1,JAX=1,OMA=1,NRW=3 --coarsest 8 \
            --network $network --pretrained ../models/$folder --crop $crop --batch $batch \
            --steps 10000 --stop-after $stop --validate-every 10000 2>&1 | tail -n 2
        cp $OUT/unfinished.pt $OUT/at-$stop.pt
    done
    python - $OUT "$word" <<'P'
import sys, torch
a, b, c = (torch.load(f"{sys.argv[1]}/at-{n}.pt", map_location="cpu", weights_only=True)["seconds"]
           for n in (100, 200, 500))
each = ((c - b) - (b - a)) / 200
print(sys.argv[2], f"{60 / each:.0f} steps a minute, start {b - a - 100 * each:.0f} s", flush=True)
P
done
echo SPEED FINISHED
