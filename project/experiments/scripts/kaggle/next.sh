#!/bin/bash
# On Prajna: waits for the end of the current training, fetches its output, and starts the missing networks again.
umask 077
cd ~/depthwizard/kaggle; k=$PWD/env/bin/kaggle; here=~/depthwizard/show/experiments/scripts/kaggle
who=$($k config view 2>/dev/null | grep -i username | awk '{print $NF}')
while :; do s=$($k kernels status $who/height-training 2>&1 | tail -1)
    case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac; sleep 300; done
date; echo "$s"
mkdir -p back_train; $k kernels output $who/height-training -p back_train > /dev/null 2>&1
find back_train -type f -size +0 -exec ls -la {} + | awk '{print $5, $NF}'
done=$(for n in C5b1 C5b2 C4b2; do [ -s back_train/$n/scenes.json ] && printf '"%s", ' $n; done)
echo "finished: $done"
[ $(ls back_train/*/scenes.json 2>/dev/null | wc -l) = 3 ] && { echo "ALL THREE FINISHED"; exit; }
sed -i "s/^FINISHED = \[\]/FINISHED = [$done]/" $here/train_run.py; grep -n "^FINISHED" $here/train_run.py
cd ~/depthwizard; bash show/experiments/scripts/kaggle/send.sh train; echo STARTED
