#!/bin/bash
/mnt/data/tools/session_start.sh
cd /mnt/data/repo
nohup scripts/run_queue.sh qwen2.5-1.5b qwen2.5 arc Q8_0 Q6_K Q5_0 Q4_K_M Q4_0 Q3_K_M Q2_K > /mnt/data/logs/queue_1.5b_arc.log 2>&1 &
echo "queue started, pid $!"
