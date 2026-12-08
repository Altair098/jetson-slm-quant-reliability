# Notes

## Power columns

`src/run.py --energy` adds power fields to every row in `results/probs/*.jsonl`, and
`src/power.py` writes one trace per run to `results/power/*.csv`. The column names come
from the Jetson Nano and were kept unchanged on the Orin, so their meaning depends on the board:

| Column (jsonl / csv)        | Jetson Nano | Jetson Orin                            |
|-----------------------------|-------------|----------------------------------------|
| `power_in_w` / `in_w`       | VDD_IN      | VDD_IN (total board input)             |
| `power_gpu_w` / `gpu_w`     | GPU rail    | VDD_CPU_GPU_CV (CPU + GPU + CV rail)   |
| `power_cpu_w` / `cpu_w`     | CPU rail    | VDD_SOC (SoC rail)                     |

The analysis uses only `power_in_w`: `energy_j`, `net_energy_j` and `idle_in_w` all come from
VDD_IN. The other two columns are logged for reference and are not used in any result.
