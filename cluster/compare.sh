#!/bin/bash
# Sends the runs C1 to C9 by the rules in docs/EXPERIMENTS.md, each group when the one before has
# its scores. Works on after the login has ended. From the folder that holds code/ and data/:
#   nohup bash code/cluster/compare.sh STEPS1 STEPS2 STEPS3 STEPS4 > logs/compare.log 2>&1 &
# The steps give the four networks the same time and come from speed.sbatch.
PATH=$PATH:/opt/slurm/bin
PAUSE=${PAUSE:-60}
TOP=$PWD
SENT=sent.txt  # one line for each run: its name and what it was given

fail() { echo "FAILED: $*  $(date)"; exit 1; }

send() {  # name, options of scripts/train.py
    for try in $(seq 60); do
        bash code/cluster/send.sh -J "$1" code/cluster/train.sbatch "${@:2}" && return
        sleep $((PAUSE * 5))
    done
    fail "no queue takes $1"
}

finished() { grep -qs "RUN FINISHED" logs/"$1"-*.out && [ -s "runs/$1/scenes.json" ]; }

wait_for() {  # names of runs. A run that ended without scores is sent again, twice at most.
    for try in 1 2 3; do
        for name in "$@"; do
            until finished "$name"; do
                # No answer from the queue is not the same as an empty queue.
                there=$(squeue -h -u "$(id -un)" -n "$name" -o %T 2>&1) && [ -z "$there" ] && break
                sleep "$PAUSE"
            done
        done
        sleep $((PAUSE / 2))  # files may arrive late over the network
        missing=
        for name in "$@"; do finished "$name" || missing="$missing $name"; done
        [ -z "$missing" ] && { echo "finished: $*  $(date)"; return; }
        [ $try = 3 ] && fail "${missing# } ended three times without scores"
        for name in $missing; do
            echo "again: $name"
            send $(grep "^$name " $SENT)
        done
    done
}

[ $# = 4 ] || fail "four numbers of steps are needed"
[ -e $SENT ] && fail "$SENT is there already, so the runs were sent before"
for i in $(seq 480); do
    grep -qs "CONVERT FINISHED" logs/dw-convert-*.out && break
    sleep "$PAUSE"
done
grep -qs "CONVERT FINISHED" logs/dw-convert-*.out || fail "the tiles are not there after 8 hours"
for source in DC NYC PHL CH ARG JAX OMA NRW; do
    count=$(ls data/training/images/train | grep -c "^${source}_")
    echo "$source $count"
    [ "$count" -ge 200 ] || fail "too few tiles from $source"
done
count=$(ls data/training/images/val | grep -c "^ATL_")
[ "$count" = 60 ] || fail "Atlanta has $count photos instead of 60"

cat > $SENT <<END
C1 --network depth-anything --pretrained ../models/depth-anything-v2-small --steps $1
C2 --network depth-anything-base --pretrained ../models/depth-anything-base --steps $2
C3 --network da3-base --pretrained ../models/da3-base --steps $3
C4 --network da3-mono-large --pretrained ../models/da3-mono-large --steps $4
END
lines=$(cat $SENT)
. venv/bin/activate
while [ -n "$lines" ]; do
    while read -r line; do send $line < /dev/null; done <<< "$lines"
    wait_for $(cut -d' ' -f1 <<< "$lines")
    lines=$(cd code && python -m cluster.next_runs "$TOP/runs" "$TOP/$SENT") || fail "no next runs"
    [ -n "$lines" ] && echo "$lines" | tee -a $SENT
done
echo "ALL NINE FINISHED  $(date)"
