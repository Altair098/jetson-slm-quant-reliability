#!/usr/bin/env bash
# Step 6: final evaluation, one configuration at a time (one GPU job at a time).
# For each config:
#   quantize if the file is missing (allocated models; baselines were built in step 2)
#   -> score the FIT splits without energy (they only feed temperature/conformal fitting)
#   -> score the 4 TEST splits WITH energy, exactly like the paper's queue
#   -> check the files are complete -> delete the model file (SHA256 is in MANIFEST.csv).
# Also scores the F16 reference on BoolQ test once (the paper has no 1.5B BoolQ run).
# Re-runnable: finished result files are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('config.yaml'))['paths']['python']))")
F16=$(python3 -c "import json;print('../'+json.load(open('config.yaml'))['paths']['f16_model'])")
log() { echo "- $(date '+%F %T') $*" | tee -a LOG.md; }
free_disk() { df -h / | awk 'NR==2{print $4}'; }
complete() {   # label split -> true if the result file has every question
    local f="results/probs/${1}_${2}_gpu.jsonl" q
    q=$("$PY" -c "import sys;sys.path.insert(0,'src');from caba_config import questions_file as f;print(sum(1 for l in open(f('$2')) if l.strip()))")
    [ -s "$f" ] && [ "$(wc -l < "$f")" -eq "$q" ]
}

cfg() { python3 -c "import json;c=json.load(open('config.yaml'));print(' '.join($1))"; }
CONFIGS=${CONFIGS:-$(cfg "[x for x in c['final_configs'] if 'same_file_as' not in c['allocated'].get(x, {})]")}
SPLITS="$(cfg "c['evaluation']['fit_sets_for_temperature']") $(cfg "c['evaluation']['test_sets']")"

if [[ " $SPLITS " == *" boolq "* ]] && ! complete F16 boolq; then
    log "STEP 6: F16 reference on BoolQ test (with energy, --no-mmap as in orin_f16.sh). Free disk: $(free_disk)"
    "$PY" src/serve_and_score.py F16 "$F16" results/probs boolq --energy > logs/final_F16.log 2>&1
fi

for c in $CONFIGS; do
    todo=""
    for s in $SPLITS; do complete "$c" "$s" || todo="$todo $s"; done
    if [ -z "$todo" ]; then echo "$c complete"; rm -f "models/qwen2.5-1.5b-$c.gguf"; continue; fi
    log "STEP 6: $c start (to do:$todo). Free disk: $(free_disk)"
    "$PY" src/quantize.py "$c" >> logs/final_quantize.log 2>&1
    m="models/qwen2.5-1.5b-$c.gguf"
    fits=""; tests=""
    for s in $todo; do case $s in *-fit) fits="$fits $s";; *) tests="$tests $s";; esac; done
    [ -n "$fits" ] && "$PY" src/serve_and_score.py "$c" "$m" results/probs $fits >> "logs/final_$c.log" 2>&1
    [ -n "$tests" ] && "$PY" src/serve_and_score.py "$c" "$m" results/probs $tests --energy >> "logs/final_$c.log" 2>&1
    ok=1
    for s in $SPLITS; do complete "$c" "$s" || ok=0; done
    if [ "$ok" = 1 ]; then
        rm -f "$m"
        log "STEP 6: $c done, all result files complete, model file deleted. Free disk: $(free_disk)"
    else
        log "STEP 6: $c INCOMPLETE, model file kept for a re-run (see logs/final_$c.log)"
    fi
done
log "STEP 6: queue finished"
