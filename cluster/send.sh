#!/bin/bash
# Sends a job to the queue whose GPU is free first. Use it like sbatch:
#   bash code/cluster/send.sh -J C1 code/cluster/train.sbatch --network ...
# To send nothing and only see when each queue would start it: ONLY_LOOK=1 bash code/cluster/send.sh ...
PATH=$PATH:/opt/slurm/bin  # missing when called through ssh
best=; soonest=
# Not dgx: our only job there failed at once, since that computer could not write the log file.
for queue in a40 l40 interactive; do  # equal times: the first one named wins
    said=$(sbatch --test-only -p $queue --qos=$queue "$@" 2>&1)
    start=$(grep -oE 'to start at [0-9T:-]+' <<< "$said" | cut -d' ' -f4)
    echo "$queue: ${start:-not possible ($(grep -oE '[A-Za-z]+Limit|Invalid.*' <<< "$said" | head -1))}"
    [ -n "$start" ] && { [ -z "$soonest" ] || [[ "$start" < "$soonest" ]]; } && best=$queue soonest=$start
done
[ -n "$best" ] || { echo "no queue takes this job"; exit 1; }
[ -n "$ONLY_LOOK" ] || sbatch -p $best --qos=$best "$@"
