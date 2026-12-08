#!/usr/bin/env bash
# Step 4: sensitivity probes (fit data only, no energy).
# For B1 and each probe P00..P13: quantize -> score ARC fit + CSQA fit on the Orin GPU
# -> delete the probe model file (B1 is kept). Results go to results/probes/.
# Safe to re-run: finished files are skipped by the paper's runner (resume) and by quantize.py.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$(python3 -c "import json,os;print(os.path.expanduser(json.load(open('config.yaml'))['paths']['python']))")
log() { echo "- $(date '+%F %T') $*" | tee -a LOG.md; }

score_fit() {   # label model_path
    "$PY" src/serve_and_score.py "$1" "$2" results/probes arc-fit csqa-fit
}

log "STEP 4: scoring B1 on fit data. Free disk: $(df -h / | awk 'NR==2{print $4}')"
score_fit B1 models/qwen2.5-1.5b-B1.gguf > logs/probe_B1.log 2>&1
for g in $(seq -w 0 13); do
    label=P$g
    if [ -s "results/probes/${label}_csqa-fit_gpu.jsonl" ] && \
       [ "$(wc -l < "results/probes/${label}_csqa-fit_gpu.jsonl")" -eq 500 ]; then
        echo "$label already scored"; continue
    fi
    "$PY" src/quantize.py "$label" >> logs/probe_quantize.log 2>&1
    score_fit "$label" "models/qwen2.5-1.5b-$label.gguf" > "logs/probe_$label.log" 2>&1
    rm -f "models/qwen2.5-1.5b-$label.gguf"
    log "probe $label scored and its model file deleted ($("$PY" src/probes.py metrics "$label" | tr -d '\n ' )). Free disk: $(df -h / | awk 'NR==2{print $4}')"
done
log "STEP 4: all probes scored."
