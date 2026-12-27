#!/bin/bash
# Looks after the three runs C5b, C4b1 and C4b2 only. Sends one that found no room, moves a waiting
# one to a40 if that starts it sooner, and ends when all three have scores. From the folder that holds code/.
PATH=$PATH:/opt/slurm/bin
BIG="--network da3-mono-large --pretrained ../models/da3-mono-large --steps 1880 --lr 1e-4"
finished() { grep -qs "RUN FINISHED" logs/"$1"-*.out && [ -s "runs/$1/scenes.json" ]; }
for round in $(seq 600); do
    left=
    for name in C5b C4b1 C4b2; do
        finished $name && continue
        left="$left $name"
        # An error of the queue is not an empty queue: then nothing is sent.
        there=$(squeue -h -u "$(id -un)" -n $name -o '%i %P %T %S' 2>/dev/null) || continue
        if [ -z "$there" ]; then
            sleep 45; again=$(squeue -h -u "$(id -un)" -n $name -o %i 2>/dev/null) || continue
            [ -z "$again" ] && ! finished $name || continue
            sent=$(cat logs/follow-$name.count 2>/dev/null || echo 0)
            [ "$sent" -ge 3 ] && { echo "FAILED: $name was sent three times"; exit 1; }
            case $name in
                C5b) more="--bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness" ;;
                C4b1) more="--seed 1" ;;
                C4b2) more="--seed 2" ;;
            esac
            said=$(bash code/cluster/send.sh -J $name code/cluster/train.sbatch $BIG $more 2>&1 < /dev/null)
            echo "$said" | grep -q "Submitted batch job" && { echo "$(date +%T) $name sent: $(tail -1 <<< "$said")"; echo $((sent + 1)) > logs/follow-$name.count; }
            continue
        fi
        read -r job queue state start <<< "$there"
        [ "$state" = PENDING ] && [ "$queue" != a40 ] || continue
        sooner=$(sbatch --test-only -p a40 --qos=a40 code/cluster/train.sbatch 2>&1 < /dev/null | grep -oE 'to start at [0-9T:-]+' | cut -d' ' -f4)
        [[ -n $sooner && ( $start = N/A || $sooner < $start ) ]] || continue
        scontrol update jobid="$job" partition=a40 qos=a40 < /dev/null && echo "$(date +%T) $name moved from $queue ($start) to a40 ($sooner)"
    done
    [ -z "$left" ] && { echo "ALL THREE FINISHED"; exit 0; }
    sleep 60
done
echo "FAILED: still not finished:$left"
