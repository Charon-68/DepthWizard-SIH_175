#!/bin/bash
#SBATCH --job-name=dw-final-gamus
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# The GAMUS command of the final test again. In job 5007 it crashed before any score, because the test
# folder had no training tiles for the simple guesses. They are linked now, nothing else is different.
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd final/code
git log -1 --format="code %H"
sha256sum -c ../SHA256SUMS || exit 1
(cd ../test && sha256sum -c --quiet test_files.sha256) || { echo "WRONG TEST FILES"; exit 1; }
python -m scripts.evaluate --split test --data ../test/gamus_v2 --out ../scores_test/gamus.json \
    ../models/v1.safetensors ../models/S4/model.safetensors ../models/final/model.safetensors
echo "ended $?"; echo "GAMUS test FINISHED"
