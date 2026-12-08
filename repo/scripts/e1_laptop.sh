#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=qwen2.5-1.5b
QUANTS="Q2_K Q3_K_M"
TAG=b5050
LLAMA=${LLAMA:-$HOME/tinyml/llama.cpp-cpu}
N_CALIB=320
CHUNKS=64
PORT=8080
THREADS=$(lscpu -p=core | grep -v '^#' | sort -u | wc -l)

mkdir -p logs calib
LOG=logs/e1_$(date +%Y%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1

say() { echo "[$(date +%H:%M:%S)] $*"; }
die() { say "ERROR: $*"; exit 1; }

say "preflight"
[ "${CONDA_DEFAULT_ENV:-}" = tinyml ] || die "run: conda activate tinyml"
for tool in git g++ make; do
    command -v "$tool" >/dev/null || die "$tool missing (sudo apt install build-essential git)"
done
command -v cmake >/dev/null || conda install -y -c conda-forge cmake
: "${MODELS_DIR:?run: export MODELS_DIR=~/tinyml/models}"
FP16=$(find -L "$MODELS_DIR" -name "$MODEL-instruct-fp16.gguf" -print -quit)
REF=$(find -L "$MODELS_DIR" -name "$MODEL-instruct-Q8_0.gguf" -print -quit)
[ -n "$FP16" ] || die "fp16 model not found under $MODELS_DIR"
[ -n "$REF" ] || die "Q8_0 model not found under $MODELS_DIR"
QDIR=$(dirname "$REF")
for q in $QUANTS; do
    [ -f "$QDIR/$MODEL-instruct-$q.gguf" ] || die "missing $QDIR/$MODEL-instruct-$q.gguf"
done
for f in data/arc/qcal.jsonl data/arc/test.jsonl "results/probs/${MODEL}_Q8_0_arc-qcal_gpu.jsonl"; do
    [ -f "$f" ] || die "missing $f"
done
FREE_GB=$(df -Pk "$QDIR" | awk 'NR==2 {print int($4 / 1048576)}')
[ "$FREE_GB" -ge 5 ] || die "need 5 GB free in $QDIR, have $FREE_GB GB"
say "fp16=$FP16"
say "quant dir=$QDIR  threads=$THREADS  free=${FREE_GB}GB"

if [ ! -x "$LLAMA/build/bin/llama-server" ]; then
    say "building llama.cpp $TAG for CPU"
    [ -d "$LLAMA" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
    cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
    cmake --build "$LLAMA/build" -j "$(nproc)" --target llama-server llama-imatrix llama-quantize
fi
BIN=$LLAMA/build/bin
say "llama.cpp commit $(git -C "$LLAMA" rev-parse --short HEAD)"

say "calibration sets"
python -m src.e1_calib --model "$MODEL" --n "$N_CALIB"

for v in rand doubt; do
    out=calib/imatrix_${MODEL}_$v.dat
    if [ ! -f "$out" ]; then
        say "imatrix $v"
        "$BIN/llama-imatrix" -m "$FP16" -f "calib/arc_$v.txt" -o "$out" -c 512 \
            --chunks "$CHUNKS" -t "$THREADS" > "logs/imatrix_$v.log" 2>&1 || die "imatrix $v failed, see logs/imatrix_$v.log"
    fi
done

say "reproducibility check: requantize Q2_K on this machine"
CHECK="$QDIR/_check_Q2_K.gguf"
"$BIN/llama-quantize" "$FP16" "$CHECK" Q2_K "$THREADS" > logs/quantize_check.log 2>&1
A=$(sha256sum "$CHECK" | cut -d' ' -f1)
B=$(sha256sum "$QDIR/$MODEL-instruct-Q2_K.gguf" | cut -d' ' -f1)
if [ "$A" = "$B" ]; then say "Q2_K laptop == Q2_K Jetson (sha256 $A)"; else say "Q2_K differs: laptop $A jetson $B"; fi
rm -f "$CHECK"

for q in $QUANTS; do
    for v in rand doubt; do
        out="$QDIR/$MODEL-instruct-$q-imx-$v.gguf"
        if [ ! -f "$out" ]; then
            say "quantize $q with imatrix $v"
            "$BIN/llama-quantize" --imatrix "calib/imatrix_${MODEL}_$v.dat" "$FP16" "$out" "$q" "$THREADS" \
                > "logs/quantize_${q}_$v.log" 2>&1 || die "quantize $q $v failed"
        fi
    done
done
sha256sum "$QDIR"/$MODEL-instruct-*-imx-*.gguf | tee logs/e1_models_sha256.txt

healthy() {
    python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" 2>/dev/null
}

evaluate() {
    local label=$1 path=$2
    say "evaluate $label"
    "$BIN/llama-server" -m "$path" -c 2048 -t "$THREADS" --port "$PORT" > "logs/server_e1_$label.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 90); do healthy && break; sleep 2; done
    if healthy; then
        python -m src.run --questions data/arc/test.jsonl --model "$MODEL" --quant "$label" \
            --family qwen2.5 --device cpu || say "run failed for $label"
    else
        say "server for $label did not start, see logs/server_e1_$label.log"
    fi
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    sleep 5
}

evaluate Q2_K "$QDIR/$MODEL-instruct-Q2_K.gguf"
evaluate Q2_K-imx-doubt "$QDIR/$MODEL-instruct-Q2_K-imx-doubt.gguf"
evaluate Q2_K-imx-rand "$QDIR/$MODEL-instruct-Q2_K-imx-rand.gguf"
evaluate Q3_K_M "$QDIR/$MODEL-instruct-Q3_K_M.gguf"
evaluate Q3_K_M-imx-doubt "$QDIR/$MODEL-instruct-Q3_K_M-imx-doubt.gguf"
evaluate Q3_K_M-imx-rand "$QDIR/$MODEL-instruct-Q3_K_M-imx-rand.gguf"
evaluate Q8_0 "$REF"

say "analysis"
python -m src.e1_analyze --model "$MODEL" | tee results/tables/e1_summary.txt
say "done, log in $LOG"
