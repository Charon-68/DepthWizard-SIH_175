# Pauses the training queue below 25% on battery, so that the Mac is not drained.
while pgrep -f queue5.sh > /dev/null; do
  b=$(pmset -g batt); p=$(echo "$b" | grep -oE '[0-9]+%' | tr -d %)
  if echo "$b" | grep -q "discharging" && [ "$p" -lt 25 ]; then
    pkill -f queue5.sh; pkill -f scripts.train; echo "paused at $p% $(date +%H:%M)"; exit
  fi
  sleep 30
done
echo "queue ended $(date +%H:%M)"; cat ~/Downloads/DepthWizard-SIH2026/experiments/logs/queue5.log
