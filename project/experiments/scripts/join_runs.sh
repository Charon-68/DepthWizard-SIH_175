#!/bin/bash
# Grey and 2.5 m photos (an imitation of Cartosat) and mirrored looks: join_runs.sh MODEL NAME
cd "$(dirname "$0")/../../code"
py=(../tools/heavy ../tools/python/bin/python -W ignore)
"${py[@]}" ../experiments/scripts/join_cache.py "$1" "$2_grey25" swiss --grey --pixel 2.5
"${py[@]}" ../experiments/scripts/join_cache.py "$1" "$2_25" swiss --pixel 2.5
"${py[@]}" ../experiments/scripts/join_cache.py "$1" "$2_grey" swiss --grey
"${py[@]}" ../experiments/scripts/join_cache.py "$1" "$2_flips" swiss imphal --flips
for a in "$2_flips" "$2_grey" "$2_25 2.5" "$2_grey25 2.5"; do
    echo "== $a"
    "${py[@]}" ../experiments/scripts/join_try.py $a | grep -E "Swiss|^alone|^now|away 0.9|x 0.9"
done
