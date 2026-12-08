# CABA explained in plain words

This page explains what was done, what each script does, and how to read the results, so you
can explain it to your professor. The exact numbers are in `REPORT_auto.md`, which the computer
writes from the result files.

## The idea in one paragraph

To make a model small enough for the Jetson, we store its numbers with fewer bits
("quantization"). Fewer bits make it smaller, but also less accurate and often badly
*confident*: it may say "I am 95% sure" when it is right only 60% of the time. Some layers of
the model are more sensitive than others, so a smart method gives the sensitive layers more bits
and the others fewer, at the same total file size. Published methods choose layers by how much
the model's answers change (a measure called JSD). Our idea, CABA, was to choose layers by how
much their compression damages the model's *confidence* instead.

## What we did, step by step

1. **Checked the pipeline.** We re-ran 20 questions with an existing model file and got exactly
   the same answers as the paper, so our measuring setup is identical to the paper's.
2. **Built a newer compression tool** (a recent `llama-quantize`). The old one cannot give
   different layers different bit levels. The paper's own inference program can still run the
   new files, so all results use the same runtime as the paper.
3. **Made the baseline files** (B1 = Q2_K, B2 = Q3_K_M, and versions with an "importance
   matrix"), all with the same tool, so the comparison is fair.
4. **Wrote the plan down before testing** (`config.yaml`, with a fingerprint in
   `logs/preregistration.sha256`): which layer groups, which scores, which size budgets. This
   stops us from adjusting the method after seeing results without saying so.
5. **Probed the layers.** The 28 layers form 14 pairs. For each pair we made a file where only
   that pair gets more bits (Q4_K instead of Q2_K), and measured it on practice questions (the
   "fit" split; the "test" questions were never used for any choice).
6. **Checked our own work.** We confirmed that each probe file changes only its own two layers,
   that rebuilding gives identical files, and that upgrading *all* layers gives Q4-level
   accuracy. So the tool works.
7. **Found a problem with our original idea** (see below) and, with your approval, added a
   corrected version, clearly labelled as decided after seeing the probes.
8. **Final test** on ARC, CSQA and MMLU with energy measurement, one model at a time.

## The honest story of the results

**The original CABA idea failed, for a reason we can show.** All these models are very
*overconfident*. Even the full, uncompressed model is so overconfident that, by the raw
confidence measures (NLL and ECE), it looks *worse* than the heavily compressed Q2_K model.
So "raw confidence damage" mostly rewarded layers whose compression made the model *less sure of
itself*, which is not the same as keeping it close to the original. A simple fix for
overconfidence already exists: one number, the "temperature", that softens all the
probabilities. After applying it, almost all the differences between layers disappear.

**The corrected version (CABA-NLL)** measures damage *after* the temperature correction. It
ranks the files in the right order (full model best, Q2_K worst). But it then agreed strongly
with the published JSD method: at the larger budget it chose exactly the same layers (so N1 is
the same file as J1), and at the smaller budget it differed by one layer pair (N2 vs J2).

**What the final test answers:**
- Does smart layer allocation (J1) beat the standard Q3_K_M file (B2) at the same size?
- Does adding the importance matrix (J1i) help further, compared with B2 and with B3?
- Does CABA-NLL's one-layer difference (N2 vs J2) matter?
- How does everything compare with plain Q2_K (B1)?

The answers, with p-values, are in `REPORT_auto.md` sections 4 and 5. A p-value below 0.05
means the difference is unlikely to be luck; above 0.05 means we cannot tell the two apart with
this many questions.

## How to explain it to your professor (suggested)

- The enhancement modifies an existing method (layer-wise mixed precision, like TAQ-KL / LieQ)
  by changing *what it optimises*: confidence instead of output similarity.
- It was pre-registered, then tested honestly. The raw version failed because quantized and
  full models are all overconfident, which makes raw confidence a misleading signal. This is a
  finding in itself: **confidence-based layer selection must correct for overconfidence first.**
- After that correction, confidence-aware selection largely agrees with the published JSD
  selection. Whether allocation beats the standard formats at equal size is the measured result
  in the report.

## What each file does

| File | In plain words |
|---|---|
| `config.yaml` | All settings in one place: paths, the plan written before testing, and every later change with its reason |
| `src/caba_config.py` | Reads the settings and lets our code borrow the paper's code without copying it |
| `src/score.py` | Asks the model all questions of one set, using the paper's own question program |
| `src/serve_and_score.py` | Starts the model on the GPU exactly as the paper did, runs `score.py`, stops it |
| `src/quantize.py` | Makes a compressed model file and records its size and fingerprint (SHA256) |
| `src/probes.py` | Measures each layer-pair probe and computes the two scores and the allocation |
| `src/checks.py` | The safety checks (files correct, results not noise, effect of temperature) |
| `src/evaluate.py` | Checks result files are complete and computes the metrics for one model and set |
| `src/final_report.py`, `make_report.py` | Turn all results into tables, figures and `REPORT_auto.md` |
| `src/verify_untouched.py` | Confirms nothing outside this folder was changed |
| `scripts/step4_probes.sh` | Runs the 14 probes |
| `scripts/step6_final.sh`, `run_final.sh` | Run the final tests, one model at a time, safe to restart |
| `LOG.md` | Diary of every step, with times and results |

## Words used

- **Accuracy:** share of questions answered correctly.
- **Confidence:** the probability the model gives to its own answer.
- **ECE:** average gap between confidence and actual accuracy (0 = perfectly honest confidence).
- **NLL:** how surprised the model is by the right answer (lower is better).
- **Temperature scaling:** one number that makes all probabilities softer or sharper; fitted on
  practice questions.
- **JSD:** how different the compressed model's answer probabilities are from the full model's.
- **McNemar test:** compares two models on the same questions, counting only questions where
  one is right and the other wrong.
- **Bootstrap CI:** range of plausible values, found by re-sampling the questions 1000 times.
