#!/bin/bash
# Packs all training and validation tiles, the 12 Swiss validation scenes and the network that training starts
# from into one tar per source. Run on Prajna in ~/depthwizard. Kaggle unpacks .tar files by itself.
umask 077
cd ~/depthwizard; out=$PWD/kaggle/training; mkdir -p $out
one() {  # one source of tiles
    cd ~/depthwizard/data/training
    find images/train heights/train classes/train -name "$1_*.h5" | sort > $out/$1.list
    tar cf $out/$1.part --owner=0 --group=0 --numeric-owner -T $out/$1.list && mv $out/$1.part $out/$1.tar && echo "$1 $(wc -l < $out/$1.list) files"
}
export -f one; export out
printf '%s\n' NRW PHL OMA DC ARG NYC JAX CH | xargs -P 3 -I{} nice -n 15 bash -c 'one {}'
cd ~/depthwizard/data/training && find images/val heights/val classes/val -name "*.h5" | sort > $out/VAL.list
nice tar cf $out/VAL.tar --owner=0 --group=0 --numeric-owner -T $out/VAL.list
cd ~/depthwizard && val=$(python3 -c '
import json, glob, os
for p in sorted(glob.glob("data/scenes/ch_*/scene.json")):
    if json.load(open(p))["request"]["split"] == "val": print(os.path.dirname(p))')
nice tar cf $out/SCENES.tar --owner=0 --group=0 --numeric-owner -C data $(sed 's#data/##' <<< "$val")
nice tar cf $out/START.tar --owner=0 --group=0 --numeric-owner -h models/da3-mono-large
echo PACKED
