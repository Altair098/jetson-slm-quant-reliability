#!/bin/bash
/mnt/data/tools/session_start.sh
cd /mnt/data/repo
Q="F16 Q8_0 Q6_K Q5_0 Q4_K_M Q4_0 Q3_K_M Q2_K"
nohup sh -c "
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 arc fit $Q
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 csqa test $Q
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 csqa fit $Q
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 mmlu test $Q
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 boolq fit $Q
scripts/run_queue.sh qwen2.5-0.5b qwen2.5 boolq test $Q
" > /mnt/data/logs/queue_0.5b_all.log 2>&1 &
echo "0.5B queue started, pid $!"
