#!/bin/bash
# Builds the private package for Kaggle. Run on Prajna, in ~/depthwizard:  bash show/experiments/scripts/kaggle/pack.sh
set -e
umask 077
cd ~/depthwizard
out=kaggle/data; mkdir -p $out kaggle/script; list=kaggle/files.txt
val=$(python3 -c '
import json, glob, os
for p in sorted(glob.glob("data/scenes/ch_*/scene.json")):
    if json.load(open(p))["request"]["split"] == "val": print(os.path.dirname(p))')
{
    for d in scripts src website viewer splits examples cluster; do find show/code/$d -type f; done
    ls show/code/requirements.txt show/code/pyproject.toml show/experiments/scripts/join_*.py
    find $val data/kerala/open show/data/showcase show/data/gamus_v2 show/data/imphal_laser/points -type f
    ls try/india/imphal_all.tif runs/C5b/model.safetensors
    for place in ARG CH DC JAX NRW NYC OMA PHL; do ls -U data/training/images/train/${place}_* | head -3; done
    for place in ATL CH DC NRW NYC PHL; do ls -U data/training/images/val/${place}_* | head -2; done
} | grep -v -E '/\._|__pycache__|\.pyc$|CLAUDE|/log/' > $list
grep '/images/' $list | sed -E 's/_(RGB|IMG)\.h5$//' | while read -r tile; do
    ls "${tile/images/heights}_AGL.h5" "${tile/images/classes}_CLS.h5" 2>/dev/null
done > kaggle/more.txt || true
sort -u -o $list $list kaggle/more.txt; rm kaggle/more.txt  # tar turns a file named twice into a broken link
# The name keeps Kaggle from unpacking it. No owner names go in.
tar cf $out/package.bin --owner=0 --group=0 --numeric-owner -T $list -C ~ --transform 's,^\.cache/,cache/,' .cache/depthwizard
wc -l < $list; ls -la $out; sha256sum $out/package.bin
