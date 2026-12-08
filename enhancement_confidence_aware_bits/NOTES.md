# NOTES: which existing code CABA reuses

CABA never copies or edits the paper's code. It imports it from `~/tinyml/repo/src`
(the paper's package; `src/caba_config.py` puts `~/tinyml/repo` on the Python path).
So prompts, scoring and metrics are exactly the paper's.

## Reused functions, in simple words

| Function (file in repo/src) | What it does | Where CABA uses it |
|---|---|---|
| `run.main()` (run.py) | The paper's question runner. For each question it builds the prompt, asks the server for one token, reads the letter probabilities, measures time and (with `--energy`) power, and writes one JSON line. It also measures the idle power for 10 s after a 5 s warm-up. | `src/score.py` calls it for every scoring run (sanity check, probes, final evaluation). |
| `build_prompt()` (prompt.py) | Formats a question and its options into the fixed Qwen chat prompt ("Answer with the letter only."). | Used inside `run.main()`. |
| `LlamaServerClient.score()`, `parse_reply()` (client.py) | Sends the prompt to llama-server, takes the top-50 next-token log-probabilities, adds up the probability of each answer letter and renormalises. | Used inside `run.main()`. |
| `PowerSampler` (power.py) | Reads the INA3221 power monitor about 100 times per second in a background thread; gives the mean power over any time window. | Used inside `run.main()` with `--energy`. |
| `Table` (common.py) | Turns a result file into arrays: option probabilities (clipped and renormalised), gold answer index, energy, latency. | All analysis scripts. |
| `nll()` (common.py) | Mean negative log-probability of the correct option ("how surprised the model is by the right answer"). | Probe metrics, final metrics. |
| `ece()` (common.py) | Expected calibration error, 15 equal-width bins: the average gap between how confident the model is and how often it is right. | Probe metrics, final metrics. |
| `brier()` (common.py) | Brier score: squared distance between the probability vector and the one-hot correct answer. | Final metrics. |
| `fit_temperature()`, `scale()` (common.py) | Finds the single temperature T that minimises NLL on a fit set, and applies it (softens or sharpens the probabilities). | Final metrics (ECE/NLL after temperature scaling, T fitted on the fit split). |
| `folds()` (common.py) | Decides the fitting protocol: use the fit split if there is one, otherwise two-fold cross-fitting (split by a hash of the question id). | MMLU temperature and conformal threshold, exactly as in the paper. |
| `mcnemar()` (common.py) | Exact McNemar test (binomial test on the questions where two models disagree in correctness). | C vs J, C vs B2, C vs B1. |
| `acc_ci()` (e1_analyze.py) | 95% bootstrap confidence interval of accuracy (1000 resamples, seed 0). | Final accuracy CIs. |
| `jsd()` (e1_analyze.py) | Mean Jensen-Shannon divergence (base 2) between two sets of option distributions. | Probe JSD to F16, final JSD to F16. |
| `conformal_threshold()`, `lac_scores()`, `lac_sets()`, `set_stats()` (reliability.py) | LAC conformal prediction: from a fit set, find the score threshold so that answer sets contain the right answer at least 90% of the time (alpha = 0.1); then build the sets and report coverage and mean set size. | Final conformal coverage and set size (same procedure as `reliability.evaluate_quant`). |

## Existing files CABA reads (never writes)

- F16 model: `models/fp16/qwen2.5-1.5b-instruct-fp16.gguf` (input to every quantization; also scored once on BoolQ for the reference, because the paper has no 1.5B BoolQ run).
- Q8_0 model: `models/quant/qwen2.5-1.5b/qwen2.5-1.5b-instruct-Q8_0.gguf` (step-0 sanity check only).
- Random imatrix (E1): `repo/calib/imatrix_qwen2.5-1.5b_rand.dat` (320 random ARC qcal questions, 64 chunks of 512 tokens).
- Question files: `repo/data/{arc,csqa,boolq}/{fit,test}.jsonl`, `repo/data/mmlu/test.jsonl`.
- Paper's Orin F16 outputs (the reference distribution for JSD/agreement): `repo/results/probs/qwen2.5-1.5b_F16_{arc,arc-fit,csqa,csqa-fit,mmlu}_gpu.jsonl`.
- Inference build: `llama.cpp-orin/build/bin/llama-server` (b5050, commit 23106f9), the paper's runtime.

## Wrappers written instead of edits

- `src/score.py`: `run.main()` writes its power trace and run record to the *relative* folders
  `results/power` and `results/runs`. The wrapper changes the working directory to this folder
  first and passes `--out`, so nothing is written into `repo/results`. No behaviour changes.
- `src/serve_and_score.py`: the paper's server procedure lives inside shell scripts with a fixed
  queue (`repo/scripts/orin_queue.sh`, `run_one()`), so it cannot be imported. This file repeats
  the same steps (page-cache drop, `-ngl 99 -c 2048`, wait for /health, score, stop, pause 10 s).
- `src.common.load()` and `reliability.evaluate_quant()` look files up by the paper's naming in
  the relative folder `results/probs`; CABA's analysis loads files by explicit path and then calls
  the same metric functions.
