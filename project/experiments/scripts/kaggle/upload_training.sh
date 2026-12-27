#!/bin/bash
# Waits for pack_training.sh, checks the tars and uploads them as one private dataset. On Prajna.
umask 077
cd ~/depthwizard/kaggle; k=$PWD/env/bin/kaggle
until grep -q PACKED packing.txt; do pgrep -u $USER -f pack_training.sh > /dev/null || { sleep 5; grep -q PACKED packing.txt || { echo "PACKING FAILED"; exit 1; }; }; sleep 15; done
mkdir -p lists; mv training/*.list lists/
files=$(ls training/*.tar | wc -l); [ $files = 11 ] && ! ls training/*.part 2>/dev/null || { echo "WRONG FILES $files"; exit 1; }
for t in training/*.tar; do n=$(basename $t .tar); [ -f lists/$n.list ] || continue
    [ $(tar tf $t | wc -l) = $(wc -l < lists/$n.list) ] || { echo "INCOMPLETE $n"; exit 1; }; done
who=$($k config view 2>/dev/null | grep -i username | awk '{print $NF}')
echo "{\"title\": \"Height training tiles\", \"id\": \"$who/height-training-tiles\", \"licenses\": [{\"name\": \"other\"}]}" > training/dataset-metadata.json
date; du -sh training
nice $k datasets create -p training 2>&1 | tr '\r' '\n' | grep -E "Starting|successful|rror|private|public|fail"  # private unless --public
date; echo UPLOAD ENDED
