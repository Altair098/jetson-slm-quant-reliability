#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=qwen2.5-1.5b
LLAMA=${LLAMA:-$HOME/tinyml/llama.cpp-cpu}
BIN=$LLAMA/build/bin
PORT=8080
THREADS=$(lscpu -p=core | grep -v '^#' | sort -u | wc -l)

LOG=logs/e1_plain_$(date +%Y%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "ERROR: $*"; exit 1; }

[ "${CONDA_DEFAULT_ENV:-}" = tinyml ] || die "run: conda activate tinyml"
: "${MODELS_DIR:?run: export MODELS_DIR=~/tinyml/models}"
[ -x "$BIN/llama-quantize" ] || die "llama.cpp build not found in $LLAMA"
FP16=$(find -L "$MODELS_DIR" -name "$MODEL-instruct-fp16.gguf" -print -quit)
REF=$(find -L "$MODELS_DIR" -name "$MODEL-instruct-Q8_0.gguf" -print -quit)
QDIR=$(dirname "$REF")

for q in Q2_K Q3_K_M; do
    out="$QDIR/$MODEL-instruct-$q-laptop.gguf"
    [ -f "$out" ] || "$BIN/llama-quantize" "$FP16" "$out" "$q" "$THREADS" > "logs/quantize_${q}_laptop.log" 2>&1
    a=$(sha256sum "$out" | cut -d' ' -f1)
    b=$(sha256sum "$QDIR/$MODEL-instruct-$q.gguf" | cut -d' ' -f1)
    say "$q laptop $a"
    say "$q jetson $b"
done
sha256sum "$QDIR"/$MODEL-instruct-*-laptop.gguf >> logs/e1_models_sha256.txt

healthy() {
    python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" 2>/dev/null
}

for q in Q2_K Q3_K_M; do
    label=$q-laptop
    say "evaluate $label"
    "$BIN/llama-server" -m "$QDIR/$MODEL-instruct-$label.gguf" -c 2048 -t "$THREADS" --port "$PORT" \
        > "logs/server_e1_$label.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 90); do healthy && break; sleep 2; done
    if healthy; then
        python -m src.run --questions data/arc/test.jsonl --model "$MODEL" --quant "$label" \
            --family qwen2.5 --device cpu || say "run failed for $label"
    else
        say "server for $label did not start"
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    sleep 5
done

python -m src.e1_analyze --model "$MODEL" | tee results/tables/e1_summary.txt
say "done, log in $LOG"
