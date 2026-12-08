# Quantized Small Language Models on Jetson: Accuracy, Calibration and Energy

Small language models reach embedded boards through post training quantization, and they are usually judged by accuracy alone. This project measures **accuracy, calibration, fidelity, latency and energy for every question** of quantized Qwen2.5 models on two generations of NVIDIA Jetson boards, running the same model files on both. It then tests five low cost remedies, including a task probed mixed precision allocation for llama.cpp.

**Authors:** Hunain Kaisar and Muhammed Sajith Thayal, Computer Engineering Department, King Fahd University of Petroleum and Minerals.

## Key findings

- **Accuracy and calibration transfer between boards; speed and energy do not.** On the same files, accuracy differs by at most 1.3 points and calibration error by at most 0.016, while the Orin Nano is 14 to 36 times faster and uses 9 to 19 times less net energy per question than the Jetson Nano.
- **Fewer bits do not save energy** on either board, and the most efficient format differs between them.
- **Calibration can break while accuracy holds.** One 4 bit file of Qwen2.5-0.5B answers "Yes" to 98.5% of BoolQ questions at almost unchanged accuracy.
- **Remedies:**
  - E1: task matched calibration data for the llama.cpp importance matrix recovers 2.0 to 6.7 points at 2 and 3 bits.
  - E2: a temperature fitted to each format lowers calibration error 2.3 to 10.7 times; split conformal sets keep about 90% coverage as accuracy falls.
  - E3: a confidence gated cascade from 0.5B to 1.5B matches the 2 bit 1.5B model with 40 to 63% less energy.
  - E4: a binomial certification rule keeps the chosen deployment above its accuracy target, where an uncertified choice misses it in up to 82% of random splits.
  - E5: probing which layers suffer most from quantization and giving them 4 bits matches the hand tuned `Q3_K_M` format at a 5 MB smaller file; with a task matched importance matrix it is the most accurate file at that size (+1.3 points, p = 0.085) and uses 5.1% less energy per correct answer.

## Hardware and software

| Device | Setup |
|---|---|
| Jetson Orin Nano Super (8 GB) | L4T R36.4.7, JetPack 6, CUDA 12.6, MAXN SUPER |
| Jetson Nano (4 GB) | JetPack 4.6.6, CUDA 10.2, 10 W MAXN, GCC 8.5 and a small CUDA patch |
| x86-64 laptop | CPU only, used for E1 and the cross processor test |

Inference uses **llama.cpp b5050 (commit 23106f9)** on all devices. E5 builds its files with a newer llama.cpp quantizer (CPU only). Energy is read from the on board INA3221 power monitor at about 100 Hz.

## Repository layout

```
repo/                              main code, data and results
  src/                             scoring, power sampling, metrics, E1, E2, E3
  scripts/                         run queues for each board, figure script
  configs/                         run settings
  data/                            question files (ARC-Challenge, CommonsenseQA, BoolQ, MMLU)
  calib/                           E1 calibration text and importance matrices
  results/                         per question records, power traces, run manifests, tables
  figures/                         report figures
orin_results/                      Orin Nano run logs, power traces and records
enhancement_confidence_aware_bits/ E5: task probed mixed precision allocation
environment_orin.yml               conda environment
requirements_orin.txt              pip requirements
```

## Quick start

```bash
# 1. Python environment
conda env create -n orin -f environment_orin.yml
PY=~/miniforge3/envs/orin/bin/python

# 2. llama.cpp b5050 with CUDA
git clone https://github.com/ggml-org/llama.cpp llama.cpp-orin
cd llama.cpp-orin && git checkout 23106f9
cmake -B build -DGGML_CUDA=ON && cmake --build build --config Release -j 6
cd ..

# 3. Models: convert Qwen2.5-0.5B/1.5B-Instruct to F16 GGUF and quantize
#    into Q8_0 Q6_K Q5_0 Q4_K_M Q4_0 Q3_K_M Q2_K, named <model>-instruct-<FORMAT>.gguf

# 4. Quick test on five sample questions
cd repo
../llama.cpp-orin/build/bin/llama-server -m <path>/qwen2.5-0.5b-instruct-Q8_0.gguf -ngl 99 -c 2048 --port 8080 &
$PY -m src.run --questions data/sample/sample5.jsonl --model qwen2.5-0.5b --quant Q8_0 --family qwen2.5 --device gpu
```

## Reproducing the results

| Step | Command (from `repo/`) |
|---|---|
| Full benchmark on the Orin Nano | `bash scripts/orin_queue.sh` |
| Metrics | `$PY -m src.analyze --model qwen2.5-1.5b --dataset arc --device gpu --reference Q8_0` |
| E2 reliability layer | `$PY -m src.reliability --model qwen2.5-1.5b --dataset arc --alpha 0.1 --coverage 0.8` |
| E3 cascade | `$PY -m src.cascade --small qwen2.5-0.5b --small-quant Q8_0 --large qwen2.5-1.5b --large-quant Q4_K_M --dataset arc --max-drop 0.01` |
| E1 | `bash scripts/e1_laptop.sh`, then `$PY -m src.e1_analyze --model qwen2.5-1.5b --dataset arc` |
| Figures | `$PY scripts/make_figures.py --tables results/tables --out figures` |
| E5 | `cd ../enhancement_confidence_aware_bits && bash run_all.sh` (see its README and EXPLAIN.md) |

For energy runs, use the maximum power mode, run without the desktop and allow the page cache drop without a password (`orin ALL=(ALL) NOPASSWD: /usr/bin/tee /proc/sys/vm/drop_caches`). The E4 certified selection and the hand off signal study were computed from the same per question records; their scripts are not part of this repository.

## Data and models

The question files in `repo/data/` are subsets of public datasets (ARC-Challenge, CommonsenseQA, BoolQ and five MMLU subjects), split with seed 0 and checked for overlap. Each file has one question per line with the fields `qid`, `dataset`, `split`, `question`, `options`, `gold` and, for BoolQ, `context`.

Model files are not included because of their size. The F16 models are the official Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct releases; quantized files can be rebuilt with llama.cpp and checked against the recorded SHA256 digests.

## Notes on power columns

The power columns keep their Jetson Nano names on the Orin Nano:

| Column | Jetson Nano | Jetson Orin Nano |
|---|---|---|
| `power_in_w` | VDD_IN | VDD_IN (total board input) |
| `power_gpu_w` | GPU rail | VDD_CPU_GPU_CV |
| `power_cpu_w` | CPU rail | VDD_SOC |

All energy figures use `power_in_w` only.
