#!/bin/bash
# sbatch code/cluster/check_gpu.sbatch     from the folder that holds code/, venv/ and models/
#SBATCH --job-name=dw-check
#SBATCH --partition=debug
#SBATCH --qos=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=logs/%x-%j.out
. venv/bin/activate
export HF_HUB_OFFLINE=1
nvidia-smi; nproc; free -g | sed -n 2p; df -h /tmp /dev/shm | cat
cd code
python cluster/check_gpu.py ../trial ../logs/check_gpu-$SLURM_JOB_ID.json
for pair in depth-anything:depth-anything-v2-small depth-anything-base:depth-anything-base \
            da3-base:da3-base da3-mono-large:da3-mono-large; do
    echo "== ${pair%%:*}"
    python -m scripts.train --data ../trial --out ../runs/check-$SLURM_JOB_ID/${pair%%:*} \
        --network ${pair%%:*} --pretrained ../models/${pair##*:} --steps 20 --batch 8 --crop 392 \
        --workers 6 --validate-every 20 --bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness \
        --blur 0.5 --coarsest 8 2>&1 | tail -n 6
done
echo CHECK FINISHED
