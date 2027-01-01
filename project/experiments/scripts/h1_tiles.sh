#!/bin/bash
# The training tiles of H1: those of D4 and 36 sheets of Hong Kong. Run from ~/depthwizard on Prajna, before h1.sbatch
set -e
T=data/training_hk
[ ! -e $T ]
mkdir -p $T
cp -a data/training_dfc_between/. $T/
out="11NW13D 11NW18B 11NW18D 11NW19C 11NW23B 11NW24A 11NE17C 11NE21A 11NE21B 11NE22B 11NE22D 11NE23A"  # lean, or only sea
for k in images heights classes; do
    for f in $PWD/data/hongkong/T11-NW-D/$k/train/*.h5 $PWD/data/hongkong/T11-NE-C/$k/train/*.h5; do
        sheet=$(basename $f | cut -d_ -f2)
        [[ " $out " == *" $sheet "* ]] || ln -s $f $T/$k/train/
    done
done
for k in images heights classes; do echo "$k: $(ls $T/$k/train | wc -l) for training, $(ls $T/$k/train | grep -c ^HK_) of Hong Kong, $(ls $T/$k/val | wc -l) for validation"; done
