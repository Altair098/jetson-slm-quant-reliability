#!/usr/bin/env bash
# Finish the CABA final evaluation and write the report. Restart-safe: run it again at any time.
#   1. waits for any step-6 queue / scoring job that is still running (never two GPU jobs at once;
#      serve_and_score.py also holds logs/gpu.lock)
#   2. removes stale, incomplete result files (an interrupted energy run must be redone whole,
#      otherwise one file would mix two idle baselines)
#   3. runs the remaining configurations; finished ones are skipped by step6_final.sh
#   4. runs make_report.py (tables, .tex, figures, REPORT_auto.md) and the untouched-files check
# Start detached:  setsid nohup ./run_final.sh >> logs/run_final.log 2>&1 &
#   (or inside tmux:  tmux new -s final ./run_final.sh)
set -uo pipefail
cd "$(dirname "$0")"
PY=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('config.yaml'))['paths']['python']))")
export PYTHONDONTWRITEBYTECODE=1                 # never write .pyc into ../repo/src
CONFIGS_ALL="B1 B2 B3 B5 J1 J2 N2 Cpos J1i"      # N1 = same file as J1 (not run)
SPLITS="arc-fit csqa-fit arc csqa mmlu"
log() { echo "- $(date '+%F %T') RUN_FINAL: $*" >> LOG.md; echo "[$(date +%T)] $*"; }

if [ -e logs/run_final.pid ] && kill -0 "$(cat logs/run_final.pid)" 2>/dev/null; then
    echo "run_final.sh is already running (pid $(cat logs/run_final.pid))"; exit 0
fi
echo $$ > logs/run_final.pid

# 1. wait for jobs started earlier (old queue, its follow-ups, any scoring run)
while pgrep -f "scripts/step6_final.sh|serve_and_score.py|followup_after_queue.sh|chain_j1i.sh" \
        > /dev/null; do
    sleep 20
done
log "no other GPU job running; continuing. Free disk: $(df -h / | awk 'NR==2{print $4}')"

# 2. drop stale incomplete result files (only inside this folder)
for c in $CONFIGS_ALL; do
    for s in $SPLITS; do
        f="results/probs/${c}_${s}_gpu.jsonl"
        [ -f "$f" ] || continue
        q=$("$PY" -c "import sys;sys.path.insert(0,'src');from caba_config import questions_file as f;print(sum(1 for l in open(f('$s')) if l.strip()))")
        if [ "$(wc -l < "$f")" -ne "$q" ]; then
            mv "$f" "logs/stale_$(date +%H%M%S)_$(basename "$f")"
            log "moved stale incomplete $f to logs/ (will be re-run whole)"
        fi
    done
done

# 3. remaining configurations, one at a time
if CONFIGS="$CONFIGS_ALL" scripts/step6_final.sh >> logs/step6_driver.log 2>&1; then
    log "all configurations complete"
else
    log "step6_final.sh stopped with an error; see logs/step6_driver.log. Re-run ./run_final.sh"
    rm -f logs/run_final.pid; exit 1
fi

# 4. report
if "$PY" make_report.py > logs/make_report.log 2>&1; then
    log "make_report.py done: results/tables/main_results.csv/.tex, figures/, REPORT_auto.md"
else
    log "make_report.py failed; see logs/make_report.log"
fi
"$PY" src/verify_untouched.py > /dev/null 2>&1
log "untouched check: $(tail -1 logs/untouched_check.txt). FINISHED."
rm -f logs/run_final.pid
