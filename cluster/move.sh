#!/bin/bash
# A queue that is full for a moment takes no job, so a run may wait in a far slower one. Once a
# minute this looks whether a40 would start a waiting run sooner, and moves it there. Only runs
# named C1, C2 and so on. It ends when compare.sh has ended. From the folder that holds code/:
#   nohup bash code/cluster/move.sh > logs/move.log 2>&1 &
PATH=$PATH:/opt/slurm/bin
while pgrep -u "$(id -u)" -f cluster/compare.sh > /dev/null; do
    while read -r job queue name start; do
        [[ $name =~ ^C[0-9]+$ && $queue != a40 ]] || continue
        sooner=$(sbatch --test-only -p a40 --qos=a40 code/cluster/train.sbatch 2>&1 < /dev/null |
                 grep -oE 'to start at [0-9T:-]+' | cut -d' ' -f4)
        [[ -n $sooner && ( $start = N/A || $sooner < $start ) ]] || continue
        scontrol update jobid="$job" partition=a40 qos=a40 < /dev/null &&
            echo "$name moved from $queue ($start) to a40 ($sooner)"
    done <<< "$(squeue -h -u "$(id -un)" -t PENDING -o '%i %P %j %S')"
    sleep "${PAUSE:-60}"
done
