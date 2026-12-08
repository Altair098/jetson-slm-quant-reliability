#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."

MODELS_DIR=${MODELS_DIR:-$HOME/tinyml/models}
BIN=${BIN:-$HOME/tinyml/llama.cpp-orin/build/bin}
PY=${PY:-$HOME/miniforge3/envs/orin/bin/python}
PORT=8080
EXTRA=${EXTRA:-}

S=qwen2.5-0.5b
L=qwen2.5-1.5b
ALL="F16 Q8_0 Q6_K Q5_0 Q4_K_M Q4_0 Q3_K_M Q2_K"
CORE="F16 Q8_0 Q4_K_M Q3_K_M Q2_K"

mkdir -p logs results/probs results/power results/runs
LOG=logs/orin_queue_$(date +%Y%m%d_%H%M).log
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }

model_path() {
    local name
    if [ "$2" = F16 ]; then name="$1-instruct-fp16.gguf"; else name="$1-instruct-$2.gguf"; fi
    find -L "$MODELS_DIR" -name "$name" -print -quit
}

healthy() {
    "$PY" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=2)" 2>/dev/null
}

run_one() {
    local model=$1 dataset=$2 split=$3 quant=$4
    local path
    path=$(model_path "$model" "$quant")
    if [ -z "$path" ]; then say "!!! missing model file $model $quant"; return; fi
    say "=== $model $quant $dataset $split"
    sync
    echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null || say "!!! could not drop caches"
    "$BIN/llama-server" -m "$path" -ngl 99 -c 2048 --port "$PORT" $EXTRA > "logs/server_last.log" 2>&1 &
    local pid=$!
    for _ in $(seq 1 90); do
        healthy && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 2
    done
    if healthy; then
        "$PY" -m src.run --questions "data/$dataset/$split.jsonl" --model "$model" --quant "$quant" \
            --family qwen2.5 --device gpu --energy || say "!!! run failed $model $quant $dataset $split"
    else
        say "!!! server did not start for $model $quant"
        cp logs/server_last.log "logs/server_fail_${model}_${quant}.log"
    fi
    kill "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
    sleep 10
}

pkill -f llama-server 2>/dev/null
echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null || { say "!!! passwordless drop_caches not set up"; exit 1; }
say "start: $(cat /etc/nv_tegra_release | head -1)"
say "server options: -ngl 99 -c 2048 $EXTRA"
say "power mode: $(nvpmodel -q 2>/dev/null | head -1)"
say "llama.cpp: $(git -C "$(dirname "$(dirname "$BIN")")" rev-parse --short HEAD 2>/dev/null)"
"$PY" -c "from src.power import SENSOR, RAILS; print('power sensor:', SENSOR, RAILS)"

for q in $ALL; do run_one $L arc test $q; done
for q in $ALL; do run_one $S arc test $q; done
for d in "arc fit" "csqa test" "csqa fit" "mmlu test" "boolq test" "boolq fit"; do
    for q in $ALL; do run_one $S $d $q; done
done
for d in "arc fit" "csqa test" "csqa fit" "mmlu test"; do
    for q in $CORE; do run_one $L $d $q; done
done
say "queue finished"
