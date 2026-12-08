# CABA: automatic results report

Generated 2026-12-08 06:58 by `src/final_report.py` from the result files. Every number below is read from `results/tables/final_*.csv` (do not edit by hand; re-run the script).

## 1. Configurations

| Config | What it is | MB | Q4_K groups (2 blocks each) | SHA256 (12) |
|---|---|---|---|---|
| B1 | Q2_K, no imatrix | 752.9 | - | f101bd57f64c |
| B2 | Q3_K_M, no imatrix | 924.5 | - | 584cfc8ea99b |
| B3 | Q2_K + random imatrix | 752.9 | - | e373fb7f3f1c |
| B5 | IQ2_M + random imatrix | 701.3 | - | c8c44a736230 |
| J1 | JSD allocation at T1 (published-style baseline) | 919.2 | 2 3 4 5 6 7 8 10 11 | ab91973af303 |
| J2 | JSD allocation at T2 (published-style baseline) | 826.8 | 2 5 6 8 | b9e8a7b8adea |
| J1i | J1 groups + random imatrix | 919.2 | 2 3 4 5 6 7 8 10 11 | aebe4354c0b6 |
| N2 | CABA-NLL allocation at T2 (post hoc) | 826.8 | 5 6 7 8 | 8fabfd99c693 |
| C+ | CABA-raw score, positive-only rule (pre-registered score, post-hoc rule) | 789.8 | 8 11 | 0aba55f97fb4 |

N1 (CABA-NLL at T1) chose exactly the same groups as J1 ([2, 3, 4, 5, 6, 7, 8, 10, 11]), so it is the same file and was not run separately.

## 2. Probe phase (fit split only)

Each probe raises one group of 2 transformer blocks from Q2_K to Q4_K (+18.475 MB). Ranks: 1 = most valuable group.

| Probe | Acc | NLL raw | ECE raw | NLL scaled | JSD | JSD rank | CABA-raw rank | CABA-NLL rank |
|---|---|---|---|---|---|---|---|---|
| P00 | 0.556 | 1.902 | 0.291 | 1.140 | 0.318 | 11 | 12 | 11 |
| P01 | 0.526 | 1.938 | 0.305 | 1.201 | 0.331 | 13 | 13 | 14 |
| P02 | 0.586 | 1.731 | 0.248 | 1.120 | 0.294 | 3 | 4 | 5 |
| P03 | 0.573 | 1.718 | 0.265 | 1.123 | 0.304 | 7 | 7 | 7 |
| P04 | 0.561 | 1.867 | 0.293 | 1.131 | 0.302 | 5 | 11 | 8 |
| P05 | 0.593 | 1.717 | 0.256 | 1.094 | 0.300 | 4 | 5 | 1 |
| P06 | 0.577 | 1.972 | 0.305 | 1.115 | 0.290 | 2 | 14 | 4 |
| P07 | 0.568 | 1.753 | 0.281 | 1.114 | 0.304 | 6 | 8 | 3 |
| P08 | 0.591 | 1.628 | 0.251 | 1.098 | 0.284 | 1 | 2 | 2 |
| P09 | 0.553 | 1.887 | 0.289 | 1.176 | 0.339 | 14 | 10 | 13 |
| P10 | 0.578 | 1.860 | 0.288 | 1.136 | 0.307 | 9 | 9 | 9 |
| P11 | 0.581 | 1.511 | 0.223 | 1.121 | 0.305 | 8 | 1 | 6 |
| P12 | 0.579 | 1.683 | 0.248 | 1.137 | 0.311 | 10 | 3 | 10 |
| P13 | 0.566 | 1.752 | 0.260 | 1.164 | 0.322 | 12 | 6 | 12 |

B1 on the fit data: accuracy 0.578, NLL raw 1.665, ECE raw 0.250, NLL after scaling 1.141.

Rank agreement (Kendall tau over 14 groups): jsd vs caba 0.21 (p = 0.331); jsd vs caba_ts -0.05 (p = 0.830); caba vs caba_ts -0.36 (p = 0.079); jsd vs caba_nll 0.78 (p = 1.9e-05); caba vs caba_nll 0.30 (p = 0.157).

Why the pre-registered CABA-raw score failed: on the same fit data the paper's own files give

| File | Acc | Mean conf | NLL raw | ECE raw | NLL scaled | ECE scaled |
|---|---|---|---|---|---|---|
| F16 | 0.725 | 0.969 | 1.922 | 0.245 | 0.748 | 0.070 |
| Q8_0 | 0.725 | 0.967 | 1.906 | 0.242 | 0.746 | 0.070 |
| Q4_K_M | 0.725 | 0.953 | 1.856 | 0.231 | 0.776 | 0.050 |
| Q3_K_M | 0.695 | 0.956 | 2.116 | 0.265 | 0.864 | 0.046 |
| Q2_K | 0.578 | 0.821 | 1.665 | 0.250 | 1.141 | 0.038 |

The full-precision model has a worse raw NLL (1.922) than Q2_K (1.665), because it is more overconfident. Raw NLL/ECE therefore reward blocks whose quantization makes the model less confident, not blocks that keep it closer to the full model. After temperature scaling NLL ranks the files in the expected order; ECE does not.

Noise check, probes vs B1 on fit (exact McNemar; paired bootstrap 95% CI of NLL difference):

| Blocks | Acc (B1 0.578) | McNemar p | NLL diff | CI lo | CI hi |
|---|---|---|---|---|---|
| 2-3 | 0.526 | 0.00082 | +0.274 | +0.158 | +0.391 |
| 12-13 | 0.577 | 1.000 | +0.308 | +0.208 | +0.406 |
| 16-17 | 0.591 | 0.353 | -0.037 | -0.105 | +0.032 |
| 22-23 | 0.581 | 0.875 | -0.154 | -0.194 | -0.115 |

## 3. Final results on TEST (with energy)

Means are unweighted over ARC, CSQA and MMLU. ECE_T / NLL_T: after temperature scaling (T fitted on the fit split for ARC/CSQA, two-fold cross-fitting for MMLU).

| Config | MB | ARC | CSQA | MMLU | Mean acc | ECE raw | ECE_T | NLL_T | ms/q | net J/q | net J/correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | 752.9 | 0.564 | 0.564 | 0.420 | 0.516 | 0.275 | 0.039 | 1.160 | 178 | 1.093 | 2.225 |
| B2 | 924.5 | 0.717 | 0.681 | 0.555 | 0.651 | 0.291 | 0.057 | 0.908 | 153 | 1.100 | 1.755 |
| B3 | 752.9 | 0.599 | 0.579 | 0.454 | 0.544 | 0.255 | 0.036 | 1.095 | 168 | 1.106 | 2.121 |
| B5 | 701.3 | 0.547 | 0.471 | 0.373 | 0.464 | 0.275 | 0.038 | 1.237 | 155 | 1.043 | 2.376 |
| J1 | 919.2 | 0.730 | 0.678 | 0.536 | 0.648 | 0.271 | 0.047 | 0.899 | 149 | 1.069 | 1.726 |
| J2 | 826.8 | 0.647 | 0.627 | 0.484 | 0.586 | 0.317 | 0.051 | 1.031 | 161 | 1.065 | 1.903 |
| J1i | 919.2 | 0.730 | 0.708 | 0.548 | 0.662 | 0.284 | 0.065 | 0.891 | 149 | 1.051 | 1.665 |
| N2 | 826.8 | 0.658 | 0.634 | 0.468 | 0.587 | 0.322 | 0.055 | 1.043 | 160 | 1.073 | 1.936 |
| C+ | 789.8 | 0.599 | 0.594 | 0.414 | 0.536 | 0.270 | 0.051 | 1.117 | 162 | 1.091 | 2.182 |

Accuracy 95% bootstrap CIs (1000 resamples, seed 0):

| Config | ARC | CSQA | MMLU |
|---|---|---|---|
| B1 | 0.564 [0.535, 0.593] | 0.564 [0.537, 0.593] | 0.420 [0.386, 0.452] |
| B2 | 0.717 [0.692, 0.741] | 0.681 [0.654, 0.708] | 0.555 [0.523, 0.588] |
| B3 | 0.599 [0.570, 0.625] | 0.579 [0.551, 0.606] | 0.454 [0.420, 0.489] |
| B5 | 0.547 [0.519, 0.574] | 0.471 [0.445, 0.500] | 0.373 [0.343, 0.407] |
| J1 | 0.730 [0.705, 0.753] | 0.678 [0.652, 0.706] | 0.536 [0.502, 0.572] |
| J2 | 0.647 [0.621, 0.676] | 0.627 [0.600, 0.656] | 0.484 [0.450, 0.519] |
| J1i | 0.730 [0.706, 0.753] | 0.708 [0.683, 0.735] | 0.548 [0.514, 0.582] |
| N2 | 0.658 [0.631, 0.682] | 0.634 [0.604, 0.663] | 0.468 [0.435, 0.502] |
| C+ | 0.599 [0.571, 0.627] | 0.594 [0.567, 0.624] | 0.414 [0.378, 0.446] |

## 4. Key comparisons

- **J1 vs B2** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 0.2 points lower (95% CI -1.4 to +1.0; McNemar p = 0.860, not significant at 0.05); NLL after scaling 0.013 lower (better) (95% CI -0.033 to +0.008; CI includes 0).
- **J1i vs B2** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 1.3 points higher (95% CI -0.1 to +2.7; McNemar p = 0.085, not significant at 0.05); NLL after scaling 0.021 lower (better) (95% CI -0.042 to -0.000; CI excludes 0).
- **J1i vs B3** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 12.0 points higher (95% CI +10.3 to +13.7; McNemar p = 3.4e-44, significant at 0.05); NLL after scaling 0.211 lower (better) (95% CI -0.234 to -0.188; CI excludes 0).
- **N2 vs J2** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 0.2 points higher (95% CI -1.1 to +1.6; McNemar p = 0.755, not significant at 0.05); NLL after scaling 0.011 higher (worse) (95% CI -0.006 to +0.028; CI includes 0).

Per test set (accuracy difference A - B, exact McNemar p):

| A | B | Set | Acc A | Acc B | Diff | p | NLL_T diff |
|---|---|---|---|---|---|---|---|
| J1 | B2 | arc | 0.730 | 0.717 | +0.013 | 0.258 | -0.021 |
| J1 | B2 | csqa | 0.678 | 0.681 | -0.003 | 0.832 | -0.038 |
| J1 | B2 | mmlu | 0.536 | 0.555 | -0.018 | 0.233 | +0.032 |
| J1 | B2 | all3_pooled | 0.659 | 0.661 | -0.002 | 0.860 | -0.013 |
| J1i | B2 | arc | 0.730 | 0.717 | +0.013 | 0.273 | +0.003 |
| J1i | B2 | csqa | 0.708 | 0.681 | +0.026 | 0.030 | -0.074 |
| J1i | B2 | mmlu | 0.548 | 0.555 | -0.007 | 0.703 | +0.021 |
| J1i | B2 | all3_pooled | 0.673 | 0.661 | +0.013 | 0.085 | -0.021 |
| J1i | B3 | arc | 0.730 | 0.599 | +0.131 | 3.1e-19 | -0.229 |
| J1i | B3 | csqa | 0.708 | 0.579 | +0.129 | 1e-21 | -0.244 |
| J1i | B3 | mmlu | 0.548 | 0.454 | +0.094 | 1.2e-07 | -0.138 |
| J1i | B3 | all3_pooled | 0.673 | 0.553 | +0.120 | 3.4e-44 | -0.211 |
| N2 | J2 | arc | 0.658 | 0.647 | +0.011 | 0.341 | -0.009 |
| N2 | J2 | csqa | 0.634 | 0.627 | +0.007 | 0.563 | +0.024 |
| N2 | J2 | mmlu | 0.468 | 0.484 | -0.016 | 0.295 | +0.021 |
| N2 | J2 | all3_pooled | 0.599 | 0.596 | +0.002 | 0.755 | +0.011 |

## 5. Every configuration vs B1 (Q2_K)

- **B2 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 13.5 points higher (95% CI +11.8 to +15.2; McNemar p = 8.8e-46, significant at 0.05); NLL after scaling 0.254 lower (better) (95% CI -0.282 to -0.228; CI excludes 0).
- **B3 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 2.7 points higher (95% CI +1.0 to +4.6; McNemar p = 0.005, significant at 0.05); NLL after scaling 0.064 lower (better) (95% CI -0.089 to -0.042; CI excludes 0).
- **B5 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 5.3 points lower (95% CI -7.3 to -3.3; McNemar p = 2.1e-07, significant at 0.05); NLL after scaling 0.085 higher (worse) (95% CI +0.060 to +0.112; CI excludes 0).
- **J1 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 13.3 points higher (95% CI +11.6 to +15.0; McNemar p = 2.2e-49, significant at 0.05); NLL after scaling 0.267 lower (better) (95% CI -0.292 to -0.242; CI excludes 0).
- **J2 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 7.0 points higher (95% CI +5.4 to +8.7; McNemar p = 2.1e-17, significant at 0.05); NLL after scaling 0.132 lower (better) (95% CI -0.153 to -0.111; CI excludes 0).
- **J1i vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 14.7 points higher (95% CI +13.1 to +16.5; McNemar p = 1.9e-55, significant at 0.05); NLL after scaling 0.275 lower (better) (95% CI -0.302 to -0.248; CI excludes 0).
- **N2 vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 7.3 points higher (95% CI +5.8 to +8.9; McNemar p = 8.3e-20, significant at 0.05); NLL after scaling 0.121 lower (better) (95% CI -0.140 to -0.102; CI excludes 0).
- **C+ vs B1** (pooled ARC+CSQA+MMLU, n = 3258): accuracy 2.2 points higher (95% CI +1.0 to +3.4; McNemar p = 0.00049, significant at 0.05); NLL after scaling 0.044 lower (better) (95% CI -0.055 to -0.033; CI excludes 0).

## 6. Amendments and deviations from the pre-registration

- **A1 positive-gain-only allocation** (the pre-registered rule is kept unchanged and reported as 'CABA-raw (pre-registered)'; this amended variant is reported separately and labelled as post hoc): same greedy order as the pre-registered rule, but add a group only if its gain is > 0 (the score improves vs B1); stop when no positive-gain group is left, even if the budget is not full Reason: several probes made the model worse than B1 on the fit split (for CABA-raw only 2 of 14 groups have positive gain), so the pre-registered fill-the-budget rule spends bits on groups that hurt
- **A2 CABA-TS score** (diagnostic only, post hoc; CABA-TS models are NOT built (user decision A5)): same CABA formula, but NLL and ECE measured after temperature scaling with 2-fold cross-fitting inside the fit data (src.common.folds on the pooled ARC-fit + CSQA-fit question ids) Reason: -
- **A3 reduced final evaluation** (post hoc; reported as such in REPORT.md): final evaluation of 9 configurations only (final_configs): B1, B2, B3, B5, J1, J2, TS1, TS2, Cpos. Dropped C1, C2, C1i, C2i, J1i, J2i, B4, B6. Test sets ARC, CSQA, MMLU only (BoolQ skipped). TS1/TS2 = CABA-TS score (A2) with the positive-only rule (A1). Cpos = pre-registered CABA-raw score with the positive-only rule (A1). Reason: checks showed raw NLL/ECE mostly measure overconfidence (the F16 model has worse raw NLL than Q2_K on the fit data; temperature scaling removes most differences), so the pre-registered fill-the-budget CABA-raw files C1/C2 are not run; time is limited
- **A4 CABA-NLL score** (post hoc; reported as such in REPORT.md): gain_CABA-NLL = (NLL_TS_B1 - NLL_TS_probe) / NLL_TS_B1 / delta_MB, where NLL_TS is the NLL of the correct option after temperature scaling with 2-fold cross-fitting inside the pooled ARC-fit + CSQA-fit data (src.common.folds); allocation with the positive-only rule (A1) Reason: raw NLL/ECE mostly measured overconfidence: on the fit data the F16 model has worse raw NLL (1.922) than Q2_K (1.665), and temperature scaling removes most differences between probes. NLL after scaling is monotone in quality (F16 0.748 < Q4_K_M 0.776 < Q3_K_M 0.864 < Q2_K 1.141); ECE after scaling is not (Q2_K 0.038 < F16 0.070), so ECE is dropped
- **A5 final reduced evaluation set** (): 9 configurations: B1, B2, B3, B5, J1, J2, N1 (= J1 file), N2, Cpos (C+ = pre-registered CABA-raw score with the positive-only rule, groups [8,11], 789.8 MB, reported as the pre-registered idea that failed). Not built or run: C1, C2, C1i, C2i, J1i, J2i, B4, B6, CABA-TS. Test sets ARC, CSQA, MMLU with energy; BoolQ skipped. Reason: -
- **A6 (user decision during the final queue):** N1 not run (identical groups to J1); J1i (J1 groups + random imatrix) added; main comparisons changed to J1 vs B2, J1i vs B2/B3, N2 vs J2, all vs B1.

## 7. Integrity

- Completeness: every listed result file has all questions, no duplicates, energy on every test row and one idle baseline per file (`src/evaluate.py check`).
- No TEST data was used for any choice: groups, scores, budgets, temperatures and conformal thresholds come from the fit split (MMLU: two-fold cross-fitting within test for temperature only, as in the paper).
- See `logs/untouched_check.txt` for the check that nothing outside this folder changed.
