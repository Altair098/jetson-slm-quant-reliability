#!/bin/bash
set -u
SERVER=/mnt/data/build/llama.cpp-b5050/build/bin/llama-server
PYTHON=$HOME/miniforge3/envs/jetson/bin/python
MODELS=/mnt/data/models
LOGS=/mnt/data/logs
MODEL=$1
FAMILY=$2
DATASET=$3
SPLIT=$4
shift 4

cd /mnt/data/repo
for QUANT in "$@"; do
  if [ "$QUANT" = "F16" ]; then
    FILE=$MODELS/fp16/$MODEL-instruct-fp16.gguf
  else
    FILE=$MODELS/quant/$MODEL/$MODEL-instruct-$QUANT.gguf
  fi
  echo "=== $(date '+%F %T') $MODEL $QUANT $DATASET $SPLIT"
  $SERVER -m "$FILE" -ngl 99 -c 2048 --port 8080 > "$LOGS/server_${MODEL}_${QUANT}.log" 2>&1 &
  PID=$!
  READY=0
  for i in $(seq 1 90); do
    if curl -sf http://127.0.0.1:8080/health > /dev/null; then READY=1; break; fi
    if ! kill -0 $PID 2> /dev/null; then break; fi
    sleep 2
  done
  if [ $READY -eq 1 ]; then
    $PYTHON -m src.run --questions data/$DATASET/$SPLIT.jsonl --model $MODEL --quant $QUANT \
      --family $FAMILY --device gpu --energy
  else
    echo "!!! server for $QUANT did not start, see $LOGS/server_${MODEL}_${QUANT}.log"
  fi
  kill $PID 2> /dev/null
  wait $PID 2> /dev/null
  sleep 10
done
echo "=== $(date '+%F %T') queue finished"
