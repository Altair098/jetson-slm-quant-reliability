#!/usr/bin/env bash
cd "$(dirname "$0")/.."

TOTAL_RUNS=84
TOTAL_Q=68257

LOG=$(ls -t logs/orin_queue_*.log 2>/dev/null | head -n 1)
if [ -z "$LOG" ]; then echo "no queue log yet"; exit 0; fi

first=$(ls -tr logs/orin_queue_*.log | head -n 1)
stamp=$(basename "$first" .log)
stamp=${stamp#orin_queue_}
start=$(date -d "${stamp:0:8} ${stamp:9:2}:${stamp:11:2}" +%s)
now=$(date +%s)

done_q=$(cat results/probs/*_gpu.jsonl 2>/dev/null | wc -l)
files=$(ls results/probs/*_gpu.jsonl 2>/dev/null | wc -l)
pct=$(( 100 * done_q / TOTAL_Q ))
bar=$(printf '%*s' $(( pct / 2 )) '' | tr ' ' '#')

if pgrep -f orin_queue.sh > /dev/null; then state="RUNNING"
elif grep -q "queue finished" "$LOG"; then state="FINISHED"
else state="STOPPED (not running, not finished)"
fi

echo "status:    $state"
echo "progress:  [$(printf '%-50s' "$bar")] $pct%"
echo "questions: $done_q of $TOTAL_Q    result files: $files of $TOTAL_RUNS"
elapsed=$(( now - start ))
if [ "$done_q" -gt 0 ] && [ "$state" = RUNNING ]; then
    left=$(( (TOTAL_Q - done_q) * elapsed / done_q ))
    printf "elapsed:   %dh %02dm    estimated time left: %dh %02dm\n" \
        $((elapsed/3600)) $((elapsed%3600/60)) $((left/3600)) $((left%3600/60))
fi
echo "now:       $(grep '=== ' "$LOG" | tail -n 1 | sed 's/^\[[^]]*\] === //')"
echo "last:      $(grep -E '^\[[0-9]+/[0-9]+\]' "$LOG" | tail -n 1 | cut -c1-90)"
errors=$(grep -c '!!!' "$LOG")
echo "errors:    $errors"
[ "$errors" -gt 0 ] && grep '!!!' "$LOG" | tail -n 3
