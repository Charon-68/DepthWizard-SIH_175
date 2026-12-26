#!/bin/bash
# Turns the downloaded files into training tiles, on many processors at once. Can be sent again.
#   sbatch code/cluster/convert.sbatch       from the folder that holds code/, venv/ and raw/
#SBATCH --job-name=dw-convert
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
. venv/bin/activate
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd code
OUT=../data/training
LIST=../data/gamus_without_test.json  # the final test tiles stay out until the final test
python -c "import json; a = json.load(open('splits/gpu.json')); a.pop('test'); json.dump(a, open('$LIST', 'w'))"
python -m scripts.fetch_geonrw --archive ../raw/nrw_dataset.tar.gz --out $OUT --workers 8 &
python -m scripts.scenes_to_tiles --scenes ../data/scenes --out $OUT &
for i in $(seq 7); do
    python -m scripts.fetch_satellite --raw ../raw/satellite --out $OUT --workers 1 --part $i/7 &
    python -m scripts.download_gamus_samples --tiles $LIST --raw ../raw/gamus \
        --out $OUT --part $i/7 &
done
wait
for part in train val; do
    for source in DC NYC PHL CH ARG JAX OMA ATL NRW; do
        echo "$part $source $(ls $OUT/images/$part | grep -c "^${source}_")"
    done
done
python cluster/look.py $OUT ../look
echo CONVERT FINISHED
