#!/bin/bash
/mnt/data/tools/session_start.sh
cd /mnt/data/repo
nohup sh -c 'scripts/run_queue.sh qwen2.5-1.5b qwen2.5 arc Q8_0; scripts/run_queue.sh qwen2.5-0.5b qwen2.5 arc F16 Q8_0 Q6_K Q5_0 Q4_K_M Q4_0 Q3_K_M Q2_K' > /mnt/data/logs/queue_rerun_energy.log 2>&1 &
echo "rerun started, pid $!"
