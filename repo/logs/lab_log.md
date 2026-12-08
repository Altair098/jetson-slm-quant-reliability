2026-11-27: gcc 8.5.0 built from source (--disable-bootstrap, -j3), ~36 min, installed to /mnt/data/tools/gcc-8.5.
2026-11-27: llama.cpp b5050 (23106f9) patched for CUDA 10.2: nv_bfloat16 typedef'd to half. RULE: convert models with --outtype f16, never bf16.
2026-11-27: llama.cpp b5050 + patches built (CUDA sm_53, gcc 8.5, -j2, 6 targets), ~27 min.
2026-11-27: FIRST RESULT, qwen2.5-0.5b-instruct-q4_k_m (official Qwen GGUF), MAXN+jetson_clocks, desktop running, build 3ef23bb
  CPU only (CUDA_VISIBLE_DEVICES=""): pp128 15.18+-0.22, tg32 8.55+-1.16
  ngl 0 (GPU visible):                 pp128 134.50+-0.66, tg32 5.47+-0.06
  ngl 99 (full GPU):                   pp128 137.94+-17.54, tg32 11.39+-0.07
2026-11-27: qwen2.5-0.5b-instruct-fp16.gguf downloaded, SHA256 8e0ae260...cf3fc, matches official Qwen HF listing.
2026-11-27: Qwen2.5-0.5B (hidden 896): K-quants Q2_K/Q3_K_M/Q4_K_M/Q6_K -> 145/170 tensors fall back (Q2_K,Q3_K->iq4_nl; Q4_K->q5_0; Q6_K->q8_0). Q4_0/Q5_0 -> 1/170 (output table q8_0). Use measured bits/weight, not labels.
2026-11-27: qwen2.5-1.5b-instruct-fp16.gguf re-downloaded, SHA256 fc89e330...5649, matches official Qwen HF listing.
2026-11-27: Qwen2.5-1.5B (hidden 1536): all 7 quants (Q8_0..Q2_K) exit 0, ZERO fallback warnings -> real bit-width ladder (Q8_0 1.8G ... Q2_K 719M).
2026-11-27: bits/weight table saved (logs/qwen_bpw.txt). Our quants match official Qwen sizes. Idea: memory-matched comparison, 1.5B-Q2_K (753MB) vs 0.5B-Q8_0 (676MB).
2026-11-27: Runner works end to end (src/prompt.py, client.py, run.py). sample5: 5/5 correct, mean ttft 637 ms (0.5B Q4_K_M GPU). Prompt sensitivity: Jupiter conf 0.964 (no system msg) vs 0.740 (Qwen default system msg) -> freeze one template.
2026-11-27: Data prepared (src/prepare_data.py, seed 0, datasets 2.21.0): arc 1172/299/1119, csqa 1221/500/9241, boolq 1000/500, mmlu 865 (5 subjects). No pool overlap. SHA256 in logs/data_sha256.txt.
2026-11-27: TRIAL arc50 (0.5B Q4_K_M GPU): acc 0.440, mean conf 0.680, gap +0.240 (overconfident). TTFT two-level: <=126 prompt tokens ~750 ms, >=132 tokens ~1210 ms.
2026-11-27: PROMPT CLIFF at 128 tokens (0.5B Q4_K_M, GPU): pp128 178.6 t/s (717 ms) -> pp129 113.1 t/s (1141 ms), +59% time for +1 token.
2026-11-27: ubatch test (0.5B Q4_K_M GPU, t/s, ub128 vs ub512): pp128 177.6/176.8, pp129 155.0/113.2, pp144 130.6/124.8, pp200 139.7/164.9, pp256 174.2/203.2. Not a free win; keep default -ub 512 for all experiments.
2026-11-27: GPU vs CPU check (0.5B Q4_K_M, arc50): same answer 48/50 (both flips near-ties), mean |dp| 0.027, max 0.110, mean conf 0.680 vs 0.677 (no systematic shift). Treat ~0.03 as device noise floor. TODO: repeat for Q2_K/Q3_K_M (iq4_nl, patch 2).
2026-11-27: Power via INA3221 sysfs (6-0040, in_power0/1/2 = IN/GPU/CPU, mW), chmod a+r in session_start.sh. Sensor updates >=84/s; sampling at ~100 Hz (vs tegrastats 10 Hz). No sudo in logger.
2026-11-27: Energy logger works (src/power.py 99 Hz + run.py --energy). arc20 0.5B Q4_K_M GPU: idle 2.49 W, net 3.6-4.0 J (<=128 tok) vs 5.5-5.7 J (>128 tok), mean 4.30 J/q. Re-run identical to earlier trial (deterministic).
2026-11-27: During questions (arc20, 0.5B Q4_K_M GPU): in 7.16 W, gpu 3.42 W, cpu 1.06 W, rest ~2.7 W. wall_ms - ttft_ms = 22 ms (2.4% overhead).
2026-11-27 RESULT 0.5B ARC (n=1172, GPU, desktop on): Q8_0/Q6_K lossless (agree 0.98/0.97, < device noise). Q4_0 lowest acc 0.406 but lowest ECE 0.210 (conf drops too), lowest agree 0.635, JSD 0.105. Q2_K highest ECE 0.276, NLL 1.70. Low-bit slower than F16 on Maxwell; Q8_0 best J/correct 8.07 vs Q4_0 9.87. Table: results/tables/qwen2.5-0.5b_arc_gpu.csv
2026-11-28 RESULT 1.5B ARC (n=1172, GPU, headless): idle ~2.18 W headless (vs 2.5-2.8 desktop). Q8_0 run DISTURBED (idle 4.03 W, ttft 4650 ms; likely memory pressure) -> Q8_0 energy/timing invalid, rerun. acc Q8_0 .767 ... Q4_0 .753, Q3_K_M .717, Q2_K .573 (collapse). conf ~0.97 (very overconfident). NLL improves Q8_0 1.742 -> Q4_0 1.528. Q4_K_M best J/correct 16.72. Memory-matched: 1.5B-Q2_K acc .573 vs 0.5B-Q8_0 .475, ~3x energy/correct.
2026-11-28: ARC PHASE COMPLETE (headless reruns). Probabilities identical to desktop run (deterministic). Energy repeatability <=2.6% across days. 1.5B Q8_0 corrected: 2515 ms, 13.17 J, 17.17 J/corr. 1.5B best J/corr: Q4_K_M 16.72 ~ Q6_K 16.86 (within 3%). Q6_K fastest (2364 ms).
2026-11-28: REPRODUCIBILITY: 0.5B ARC all 8 versions, desktop run (11-27) vs headless rerun (11-28, after reboot): 1172/1172 same answer, max prob diff 0.00e+00 -> bit-exact deterministic on GPU path.
2026-11-30: 5W vs 10W (ARC): 0.5B Q8_0 n=200: ttft 782->1087 ms, net 3.86->3.10 J (-20%), total ~5.75->5.43 J (-6%). 1.5B Q4_K_M n=100: ttft 3019->4268 ms, net 13.06->10.76 J (-18%), total ~20.7 J both. Probabilities identical 200/200, 100/100.
2026-11-30: E2 overhead on Jetson CPU (Python/numpy): 176.7 us/question (0.5B Q8_0: 782 ms/q -> 0.02%)
