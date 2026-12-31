#!/bin/bash
#SBATCH --job-name=dw-final
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# The commands of "The final test" in docs/EXPERIMENTS.md, sent from ~/depthwizard.
#   MODE=rehearsal  the same commands on validation and open places
#   MODE=test       once. Each command refuses to run when its scores already exist
: ${MODE:?rehearsal or test}
. venv/bin/activate
export HF_HUB_OFFLINE=1
cd final/code
git log -1 --format="code %H"; git status --short | head -3
three="../models/v1.safetensors ../models/S4/model.safetensors ../models/final/model.safetensors"
sha256sum $three
out=../scores_$MODE; mkdir -p $out
if [ $MODE = test ]; then
    sha256sum -c --quiet ../SHA256SUMS || { echo "WRONG MODEL FILES"; exit 1; }
    (cd ../test && sha256sum -c --quiet test_files.sha256) || { echo "WRONG TEST FILES"; exit 1; }
    split=test scenes=../test/scenes gamus=../test/gamus_v2 kerala=../../data/kerala/closed
else
    split=val scenes=data/scenes gamus=../rehearsal/gamus_v2 kerala=../../data/kerala/open
fi
echo "=== SCENES"; python -m scripts.evaluate_scenes --split $split --scenes $scenes --also-at 0.6 1 2.5 5 10 --out $out/scenes.json $three; echo "ended $?"
echo "=== GAMUS"; python -m scripts.evaluate --split $split --data $gamus --out $out/gamus.json $three; echo "ended $?"
echo "=== KERALA"; python -m scripts.evaluate_laser_points --photos $kerala --points $kerala --out $out/kerala.json $three; echo "ended $?"
[ $MODE = test ] && { echo "=== INDIA"; python -m scripts.evaluate_india --scenes ../test/scenes_in --out $out/india.json $three; echo "ended $?"; }
echo "FINAL $MODE FINISHED"
