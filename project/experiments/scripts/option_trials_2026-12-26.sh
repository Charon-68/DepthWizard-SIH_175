cd ~/Downloads/DepthWizard-SIH2026/code; P=../tools/python/bin/python
go(){ n=$1; shift; s=$(date +%s); if $P -m scripts.train --data /private/tmp/claude-501/s/189822840758/scratchpad/trial3 --out /private/tmp/claude-501/s/189822840758/scratchpad/runs3/$n --steps 20 --batch 2 --workers 0 --validate-every 20 "$@" > /private/tmp/claude-501/s/189822840758/scratchpad/runs3/$n.log 2>&1; then r=ok; else r=FAILED; fi; echo "$n $r $(($(date +%s)-s))s" | tee -a /private/tmp/claude-501/s/189822840758/scratchpad/runs3/summary; }
: > /private/tmp/claude-501/s/189822840758/scratchpad/runs3/summary; S4=../models/S4/model.safetensors
go plain --start $S4 --crop 252
go bins --start $S4 --crop 252 --bins 64
go kinds --start $S4 --crop 252 --kinds 0.2
go lean --start $S4 --crop 252 --lean 0.5
go sharp --start $S4 --crop 252 --sees-sharpness --blur 0.5 --coarsest 8
go shares --start $S4 --crop 252 --shares CH=2,ARG=1,JAX=1,DC=0.5,NYC=0.5,PHL=0.5
go spread --start $S4 --crop 252 --only-spread
go part --start $S4 --crop 252 --bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness --stop-after 10
go part --start $S4 --crop 252 --bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness
go base --network depth-anything-base --crop 252 --pieces 2 --bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness
go da3base --network da3-base --crop 252 --pieces 2 --bins 64 --kinds 0.2 --lean 0.5 --sees-sharpness
