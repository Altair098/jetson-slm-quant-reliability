#!/bin/bash
SERVER=/mnt/data/build/llama.cpp-b5050/build/bin/llama-server
PY=$HOME/miniforge3/envs/jetson/bin/python
cd /mnt/data/repo
run() {
  $SERVER -m "$1" -ngl 99 -c 2048 --port 8080 > /mnt/data/logs/server_5w_$3_$4.log 2>&1 &
  PID=$!
  until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 2; done
  $PY -m src.run --questions data/arc/test.jsonl --model $3 --quant $4 --family qwen2.5 --device gpu \
    --limit $2 --energy --out results/probs/$3_$4_arc_gpu-5w.jsonl
  kill $PID; wait $PID 2> /dev/null; sleep 5
}
run /mnt/data/models/quant/qwen2.5-0.5b/qwen2.5-0.5b-instruct-Q8_0.gguf 200 qwen2.5-0.5b Q8_0
run /mnt/data/models/quant/qwen2.5-1.5b/qwen2.5-1.5b-instruct-Q4_K_M.gguf 100 qwen2.5-1.5b Q4_K_M
echo "5W runs done"
