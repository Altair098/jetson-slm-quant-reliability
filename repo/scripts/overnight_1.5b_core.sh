#!/bin/bash
/mnt/data/tools/session_start.sh
cd /mnt/data/repo
Q="Q8_0 Q4_K_M Q3_K_M Q2_K"
nohup sh -c "
scripts/run_queue.sh qwen2.5-1.5b qwen2.5 arc fit $Q
scripts/run_queue.sh qwen2.5-1.5b qwen2.5 csqa test $Q
scripts/run_queue.sh qwen2.5-1.5b qwen2.5 csqa fit $Q
scripts/run_queue.sh qwen2.5-1.5b qwen2.5 mmlu test $Q
" > /mnt/data/logs/queue_1.5b_core.log 2>&1 &
echo "1.5B queue started, pid $!"
