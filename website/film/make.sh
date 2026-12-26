#!/bin/bash
# Records all shots, puts voice and pictures together: make.sh FOLDER ADDRESS OUT.mp4
# With JOIN_ONLY=1 the recorded shots are only put together again.
# FOLDER holds voice.wav and timed.json from voice.py. PUPPETEER: see record.mjs.
set -e
cd "$(dirname "$0")"
folder=$1 address=$2 out=$3
ids=($(python3 -c 'import json,sys; print(*[s["id"] for s in json.load(open(sys.argv[1]))])' "$folder/timed.json"))
if [ -z "$JOIN_ONLY" ]; then
find "$folder" -name '[0-9][0-9]-*.mp4' -delete
for part in 0 1 2; do  # three browsers at once
    mine=(); for i in "${!ids[@]}"; do [ $((i % 3)) = $part ] && mine+=("${ids[$i]}"); done
    node record.mjs "$folder" "$address" "${mine[@]}" & jobs[$part]=$!
done
for job in "${jobs[@]}"; do wait "$job"; done
fi
[ "$(ls "$folder" | grep -c '^[0-9][0-9]-.*mp4$')" = "${#ids[@]}" ] || { echo "a shot is missing"; exit 1; }
for f in "$folder"/[0-9][0-9]-*.mp4; do echo "file '$f'"; done > "$folder/list.txt"
ffmpeg -y -loglevel error -f concat -safe 0 -i "$folder/list.txt" -i "$folder/voice.wav" -c:v copy \
    -af "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000" -c:a aac -b:a 160k -movflags +faststart -shortest "$out"
python3 - "$folder/timed.json" "${out%.mp4}.srt" <<'P'
import json, sys
stamp = lambda s: f"{int(s // 3600):02}:{int(s // 60) % 60:02}:{int(s) % 60:02},{round(s % 1 * 1000) % 1000:03}"
lines = [(shot["start"] + l["from"], shot["start"] + l["to"], l["text"]) for shot in json.load(open(sys.argv[1])) for l in shot["lines"]]
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(f"{n}\n{stamp(a)} --> {stamp(b)}\n{t}\n" for n, (a, b, t) in enumerate(lines, 1)))
P
ls -la "$out"
