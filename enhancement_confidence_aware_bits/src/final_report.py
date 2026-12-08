"""Regenerate every final table, figure and REPORT_auto.md from the result files.

One command (from ~/tinyml/enhancement_confidence_aware_bits):
    ~/miniforge3/envs/orin/bin/python src/final_report.py

Final evaluation set (user decisions A5/A6, see LOG.md):
    B1 Q2_K, B2 Q3_K_M, B3 Q2_K+imatrix, B5 IQ2_M+imatrix,
    J1/J2 JSD allocation at T1/T2, J1i = J1 + imatrix,
    N2 CABA-NLL at T2 (N1 = identical groups to J1, not run), C+ CABA-raw positive-only.
Key comparisons: J1 vs B2, J1i vs B2, J1i vs B3, N2 vs J2, every config vs B1.

Reads only: results/probs, results/probes, results/tables/{probes.csv, check_*.csv,
allocation*.json}, models/MANIFEST.csv, the paper's F16/Q*_fit outputs (fit split only for the
probe-phase summary). Writes: results/tables/final_*.csv, final_results.tex, figures/final_*.png,
REPORT_auto.md. Does not touch anything the evaluation queue uses.
"""
import sys
sys.dont_write_bytecode = True   # never write .pyc files into ../repo/src/__pycache__

import csv  # noqa: E402
import json  # noqa: E402
from datetime import datetime

import numpy as np
import pandas as pd

import evaluate as ev                                    # metric helpers (read-only use)
from caba_config import (CFG, FIG_DIR, MODELS_DIR, P, TABLES_DIR, WORK, rows_by_qid)
from src.common import Table, ece, nll                   # paper's metrics

CONFIGS = ["B1", "B2", "B3", "B5", "J1", "J2", "J1i", "N2", "Cpos"]
PAIRS = [("J1", "B2"), ("J1i", "B2"), ("J1i", "B3"), ("N2", "J2")]
DISPLAY = {"Cpos": "C+"}
DESCRIPTION = {
    "B1": "Q2_K, no imatrix", "B2": "Q3_K_M, no imatrix", "B3": "Q2_K + random imatrix",
    "B5": "IQ2_M + random imatrix",
    "J1": "JSD allocation at T1 (published-style baseline)",
    "J2": "JSD allocation at T2 (published-style baseline)",
    "J1i": "J1 groups + random imatrix",
    "N2": "CABA-NLL allocation at T2 (post hoc)",
    "Cpos": "CABA-raw score, positive-only rule (pre-registered score, post-hoc rule)",
}
SETS = ev.TEST_SETS
OUT = TABLES_DIR


def fmt_p(p):
    return f"{p:.2g}" if p < 0.001 else f"{p:.3f}"


def disp(c):
    return DISPLAY.get(c, c)


# ----------------------------------------------------------------------- data
def manifest():
    with (MODELS_DIR / "MANIFEST.csv").open() as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def collect():
    configs = \
        [c for c in CONFIGS if all(ev.probs_file(c, s).exists() for s in SETS + ev.FIT_SETS)]
    missing = [c for c in CONFIGS if c not in configs]
    ok = ev.check(configs)
    if not ok:
        sys.exit("completeness check failed; not writing the report")
    sizes = ev.model_mb()
    rows, store = [], {}
    for c in configs:
        for s in SETS:
            row, st = ev.dataset_metrics(c, s, sizes)
            rows.append(row)
            store[(c, s)] = st
    return configs, missing, pd.DataFrame(rows), store


def summarise(per, configs):
    agg = per.groupby("config", sort=False).agg(
        size_mb=("size_mb", "first"), acc_mean=("acc", "mean"), ece_raw_mean=("ece_raw", "mean"),
        ece_T_mean=("ece_T", "mean"), nll_raw_mean=("nll_raw", "mean"),
        nll_T_mean=("nll_T", "mean"), conf_mean=("mean_conf", "mean"),
        agree_f16_mean=("agree_f16", "mean"), jsd_f16_mean=("jsd_f16", "mean"),
        lac_cov_mean=("lac_cov", "mean"), lac_size_mean=("lac_size", "mean"),
        ms_mean=("ms_mean", "mean"), net_j_mean=("net_j", "mean"),
        net_j_per_correct_mean=("net_j_per_correct", "mean")).reset_index()
    for metric in ("acc", "acc_lo", "acc_hi", "ece_raw", "ece_T", "nll_T", "ms_mean", "net_j"):
        wide = per.pivot(index="config", columns="dataset", values=metric)
        agg = agg.join(wide.add_prefix(f"{metric}_"), on="config")
    agg["groups"] = agg["config"].map(ev.groups_of)
    agg["display"] = agg["config"].map(disp)
    agg["description"] = agg["config"].map(DESCRIPTION)
    return agg


def comparisons(store, configs):
    pairs = [p for p in PAIRS if p[0] in configs and p[1] in configs]
    pairs += [(c, "B1") for c in configs if c != "B1"]
    rows = []
    for a, b in pairs:
        for splits in [[s] for s in SETS] + [SETS]:
            r = ev.compare(a, b, store, splits)
            r["a"], r["b"] = disp(a), disp(b)
            r["key"] = (a, b) in PAIRS
            rows.append(r)
    cols = ["a", "b", "dataset", "n", "acc_a", "acc_b", "acc_diff", "acc_diff_lo",
            "acc_diff_hi", "a_only_correct", "b_only_correct", "p_mcnemar", "nllT_diff",
            "nllT_diff_lo", "nllT_diff_hi", "identical_file", "key"]
    return pd.DataFrame(rows, columns=cols)       # also valid while results are incomplete


# --------------------------------------------------------- probe-phase summary (fit only)
def probe_phase():
    probes = pd.read_csv(TABLES_DIR / "probes.csv")
    conf = pd.read_csv(TABLES_DIR / "check_confidence.csv")
    noise = pd.read_csv(TABLES_DIR / "check_noise.csv")
    amended = json.loads((TABLES_DIR / "allocation_amended.json").read_text())
    alloc = json.loads((TABLES_DIR / "allocation.json").read_text())
    # raw vs scaled NLL of the paper's own Orin files on the same fit data
    from checks import cross_fitted
    from probes import pad
    ref = []
    for q in ("F16", "Q8_0", "Q4_K_M", "Q3_K_M", "Q2_K"):
        ps, ms, ys, keys = [], [], [], []
        for s in CFG["preregistration"]["fit_sets"]:
            r = rows_by_qid(P["existing_probs"] / f"{CFG['model']}_{q}_{s}_gpu.jsonl")
            qids = sorted(r)
            t = Table(r, qids)
            ps.append(t.p)
            ms.append(t.mask)
            ys.append(t.y)
            keys += [f"{s}:{x}" for x in qids]
        w = max(a.shape[1] for a in ps)
        p = np.concatenate([pad(a, w) for a in ps])
        m = np.concatenate([np.pad(a, ((0, 0), (0, w - a.shape[1]))) for a in ms])
        y = np.concatenate(ys)
        pt, _ = cross_fitted(p, m, y, keys)
        ref.append({"file": q, "acc": (p.argmax(1) == y).mean(), "conf": p.max(1).mean(),
                    "nll_raw": nll(p, y), "ece_raw": ece(p, y), "nll_ts": nll(pt, y),
                    "ece_ts": ece(pt, y)})
    ref = pd.DataFrame(ref)
    ref.to_csv(OUT / "final_reference_fit_calibration.csv", index=False, float_format="%.6f")
    return probes, conf, noise, amended, alloc, ref


# ------------------------------------------------------------------ outputs
def write_latex(agg):
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Confidence-aware bit allocation on Qwen2.5-1.5B-Instruct, Jetson Orin Nano "
        r"(b5050 runtime; every file made by the same quantizer from the F16 model). Accuracy per "
        r"test set; ECE (raw / after temperature scaling) and NLL after scaling are unweighted "
        r"means over ARC, CSQA and MMLU; latency and net energy are means per question. "
        r"J = JSD allocation (published style); J1i = J1 + random imatrix; N2 = CABA-NLL "
        r"(post hoc; at T1 CABA-NLL chose the same groups as J1); C+ = CABA-raw score with the "
        r"positive-only rule (post hoc).}",
        r"\label{tab:caba}",
        r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
        r"Config & MB & ARC & CSQA & MMLU & ECE raw & ECE$_T$ & NLL$_T$ & ms/q & J/q \\",
        r"\midrule"]
    for _, r in agg.iterrows():
        lines.append(
            f"{r['display']} & {r['size_mb']:.1f} & {r['acc_arc']:.3f} & {r['acc_csqa']:.3f} & "
            f"{r['acc_mmlu']:.3f} & {r['ece_raw_mean']:.3f} & {r['ece_T_mean']:.3f} & "
            f"{r['nll_T_mean']:.3f} & {r['ms_mean']:.0f} & {r['net_j_mean']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "final_results.tex").write_text("\n".join(lines) + "\n")


def style(c):
    if c.startswith("B"):
        hollow = c in ("B3", "B5")
        return dict(color="#8c8c8c", marker="o", mfc="white" if hollow else "#8c8c8c", ms=7,
                    ls="none")
    if c == "J1i":
        return dict(color="#d9822b", marker="s", mfc="white", ms=7, ls="none")
    color, marker = {"J": ("#d9822b", "s"), "N": ("#1f5fa8", "D"), "C": ("#c0392b", "X")}[c[0]]
    return dict(color=color, marker=marker, mfc=color, ms=7, ls="none")


def write_figures(per, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"arc": "ARC", "csqa": "CSQA", "mmlu": "MMLU"}
    specs = [("acc", "size_vs_accuracy.png", "Accuracy (test)"),
             ("ece_raw", "size_vs_ece.png", "ECE, raw (test)"),
             ("ece_T", "final_size_vs_ece_scaled.png", "ECE after temperature scaling (test)"),
             ("nll_T", "final_size_vs_nll_scaled.png", "NLL after temperature scaling (test)")]
    for metric, fname, ylabel in specs:
        fig, axes = plt.subplots(1, len(SETS), figsize=(4.2 * len(SETS), 3.4))
        for ax, s in zip(axes, SETS):
            d = per[per.dataset == s]
            for _, r in d.iterrows():
                ax.plot(r["size_mb"], r[metric], **style(r["config"]))
                ax.annotate(disp(r["config"]), (r["size_mb"], r[metric]), xytext=(4, 3),
                            textcoords="offset points", fontsize=7)
            ax.set_title(names[s], fontsize=9, loc="left")
            ax.set_xlabel("file size (MB)")
            ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
        labels = [("B1", "baseline"), ("B3", "baseline + imatrix"), ("J1", "JSD allocation"),
                  ("J1i", "JSD allocation + imatrix"), ("N2", "CABA-NLL (post hoc)"),
                  ("Cpos", "CABA-raw positive-only")]
        handles = [plt.Line2D([], [], **style(c)) for c, _ in labels]
        fig.legend(handles, [n for _, n in labels], loc="lower center", ncol=6, fontsize=8,
                   frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / fname, dpi=200)
        plt.close(fig)


def table_md(df, cols, headers, fmts):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f.format(r[c]) if isinstance(f, str) else f(r[c])
                                     for c, f in zip(cols, fmts)) + " |")
    return "\n".join(out)


def verdict(r):
    sig = r["p_mcnemar"] < 0.05
    direction = "higher" if r["acc_diff"] > 0 else "lower"
    acc = (f"accuracy {abs(r['acc_diff']) * 100:.1f} points {direction} "
           f"(95% CI {r['acc_diff_lo'] * 100:+.1f} to {r['acc_diff_hi'] * 100:+.1f}; "
           f"McNemar p = {fmt_p(r['p_mcnemar'])}, {'significant' if sig else 'not significant'} "
           f"at 0.05)")
    nll_sig = r["nllT_diff_hi"] < 0 or r["nllT_diff_lo"] > 0
    nll_dir = "lower (better)" if r["nllT_diff"] < 0 else "higher (worse)"
    nllt = (f"NLL after scaling {abs(r['nllT_diff']):.3f} {nll_dir} "
            f"(95% CI {r['nllT_diff_lo']:+.3f} to {r['nllT_diff_hi']:+.3f}; "
            f"{'CI excludes 0' if nll_sig else 'CI includes 0'})")
    return f"**{r['a']} vs {r['b']}** (pooled ARC+CSQA+MMLU, n = {r['n']}): {acc}; {nllt}."


def write_report(configs, missing, per, agg, comp, phase, man):
    probes, conf, noise, amended, alloc, ref = phase
    pooled = comp[comp.dataset == "all3_pooled"]
    key = pooled[pooled.key]
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    L = [f"# CABA: automatic results report", "",
         f"Generated {now} by `src/final_report.py` from the result files. Every number below is "
         f"read from `results/tables/final_*.csv` (do not edit by hand; re-run the script).", ""]
    if missing:
        L += [f"> **Incomplete:** no complete results yet for {', '.join(map(disp, missing))}.", ""]

    L += ["## 1. Configurations", "",
          table_md(agg.assign(sha=agg["config"].map(lambda c: man.get(ev.file_label(c), {})
                                                   .get("sha256", "")[:12])),
                   ["display", "description", "size_mb", "groups", "sha"],
                   ["Config", "What it is", "MB", "Q4_K groups (2 blocks each)", "SHA256 (12)"],
                   ["{}", "{}", "{:.1f}", lambda g: g or "-", "{}"]), "",
          "N1 (CABA-NLL at T1) chose exactly the same groups as J1 "
          f"({alloc['jsd']['T1']['groups']}), so it is the same file and was not run separately.",
          ""]

    L += ["## 2. Probe phase (fit split only)", "",
          "Each probe raises one group of 2 transformer blocks from Q2_K to Q4_K (+18.475 MB). "
          "Ranks: 1 = most valuable group.", "",
          table_md(conf[conf.label != "B1"].merge(probes[["label", "jsd"]], on="label"),
                   ["label", "acc", "nll_raw", "ece_raw", "nll_ts", "jsd", "rank_jsd",
                    "rank_caba", "rank_caba_nll"],
                   ["Probe", "Acc", "NLL raw", "ECE raw", "NLL scaled", "JSD", "JSD rank",
                    "CABA-raw rank", "CABA-NLL rank"],
                   ["{}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.0f}", "{:.0f}",
                    "{:.0f}"]), ""]
    b1 = conf[conf.label == "B1"].iloc[0]
    tau = amended["kendall_tau"]
    L += [f"B1 on the fit data: accuracy {b1['acc']:.3f}, NLL raw {b1['nll_raw']:.3f}, "
          f"ECE raw {b1['ece_raw']:.3f}, NLL after scaling {b1['nll_ts']:.3f}.", "",
          "Rank agreement (Kendall tau over 14 groups): "
          + "; ".join(f"{k.replace('_vs_', ' vs ')} {v['tau']:.2f} (p = {fmt_p(v['p'])})"
                      for k, v in tau.items()) + ".", "",
          "Why the pre-registered CABA-raw score failed: on the same fit data the paper's own "
          "files give", "",
          table_md(ref, ["file", "acc", "conf", "nll_raw", "ece_raw", "nll_ts", "ece_ts"],
                   ["File", "Acc", "Mean conf", "NLL raw", "ECE raw", "NLL scaled",
                    "ECE scaled"],
                   ["{}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}"]), "",
          f"The full-precision model has a worse raw NLL ({ref.iloc[0]['nll_raw']:.3f}) than "
          f"Q2_K ({ref.iloc[-1]['nll_raw']:.3f}), because it is more overconfident. Raw NLL/ECE "
          "therefore reward blocks whose quantization makes the model less confident, not blocks "
          "that keep it closer to the full model. After temperature scaling NLL ranks the files "
          "in the expected order; ECE does not.", "",
          "Noise check, probes vs B1 on fit (exact McNemar; paired bootstrap 95% CI of NLL "
          "difference):", "",
          table_md(noise, ["blocks", "acc_probe", "p_mcnemar", "nll_diff", "nll_diff_lo",
                           "nll_diff_hi"],
                   ["Blocks", "Acc (B1 %.3f)" % noise.iloc[0]["acc_B1"], "McNemar p",
                    "NLL diff", "CI lo", "CI hi"],
                   ["{}", "{:.3f}", fmt_p, "{:+.3f}", "{:+.3f}", "{:+.3f}"]), ""]

    L += ["## 3. Final results on TEST (with energy)", "",
          "Means are unweighted over ARC, CSQA and MMLU. ECE_T / NLL_T: after temperature "
          "scaling (T fitted on the fit split for ARC/CSQA, two-fold cross-fitting for MMLU).", "",
          table_md(agg, ["display", "size_mb", "acc_arc", "acc_csqa", "acc_mmlu", "acc_mean",
                         "ece_raw_mean", "ece_T_mean", "nll_T_mean", "ms_mean", "net_j_mean",
                         "net_j_per_correct_mean"],
                   ["Config", "MB", "ARC", "CSQA", "MMLU", "Mean acc", "ECE raw", "ECE_T",
                    "NLL_T", "ms/q", "net J/q", "net J/correct"],
                   ["{}", "{:.1f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}", "{:.3f}",
                    "{:.3f}", "{:.0f}", "{:.3f}", "{:.3f}"]), "",
          "Accuracy 95% bootstrap CIs (1000 resamples, seed 0):", "",
          "\n".join(["| Config | " + " | ".join(s.upper() for s in SETS) + " |",
                     "|---|" + "---|" * len(SETS)]
                    + [f"| {r['display']} | " + " | ".join(
                        f"{r[f'acc_{s}']:.3f} [{r[f'acc_lo_{s}']:.3f}, {r[f'acc_hi_{s}']:.3f}]"
                        for s in SETS) + " |" for _, r in agg.iterrows()]), ""]

    L += ["## 4. Key comparisons", ""]
    L += [f"- {verdict(r)}" for _, r in key.iterrows()]
    L += ["", "Per test set (accuracy difference A - B, exact McNemar p):", "",
          table_md(comp[comp.key], ["a", "b", "dataset", "acc_a", "acc_b", "acc_diff",
                                    "p_mcnemar", "nllT_diff"],
                   ["A", "B", "Set", "Acc A", "Acc B", "Diff", "p", "NLL_T diff"],
                   ["{}", "{}", "{}", "{:.3f}", "{:.3f}", "{:+.3f}", fmt_p, "{:+.3f}"]), "",
          "## 5. Every configuration vs B1 (Q2_K)", ""]
    L += [f"- {verdict(r)}" for _, r in pooled[~pooled.key].iterrows()]
    L += ["", "## 6. Amendments and deviations from the pre-registration", ""]
    for a in CFG.get("amendments", []):
        L.append(f"- **{a['id']} {a.get('name', '')}** ({a.get('status', '')}): "
                 f"{a.get('rule', a.get('change', ''))} Reason: {a.get('reason', '-')}")
    L += ["- **A6 (user decision during the final queue):** N1 not run (identical groups to J1); "
          "J1i (J1 groups + random imatrix) added; main comparisons changed to J1 vs B2, "
          "J1i vs B2/B3, N2 vs J2, all vs B1.", "",
          "## 7. Integrity", "",
          f"- Completeness: every listed result file has all questions, no duplicates, energy on "
          f"every test row and one idle baseline per file (`src/evaluate.py check`).",
          "- No TEST data was used for any choice: groups, scores, budgets, temperatures and "
          "conformal thresholds come from the fit split (MMLU: two-fold cross-fitting within "
          "test for temperature only, as in the paper).",
          "- See `logs/untouched_check.txt` for the check that nothing outside this folder "
          "changed."]
    (WORK / "REPORT_auto.md").write_text("\n".join(L) + "\n")


def main():
    configs, missing, per, store = collect()
    per.to_csv(OUT / "final_per_dataset.csv", index=False, float_format="%.6f")
    agg = summarise(per, configs)
    agg.to_csv(OUT / "final_results.csv", index=False, float_format="%.6f")
    comp = comparisons(store, configs)
    comp.to_csv(OUT / "final_comparisons.csv", index=False, float_format="%.6f")
    write_latex(agg)
    write_figures(per, agg)
    phase = probe_phase()
    write_report(configs, missing, per, agg, comp, phase, manifest())
    pd.set_option("display.width", 250)
    print(agg[["display", "size_mb", "acc_arc", "acc_csqa", "acc_mmlu", "acc_mean",
               "ece_raw_mean", "ece_T_mean", "nll_T_mean", "ms_mean", "net_j_mean"]]
          .to_string(index=False, float_format="%.3f"))
    print(comp[comp.dataset == "all3_pooled"][["a", "b", "acc_diff", "acc_diff_lo",
                                                "acc_diff_hi", "p_mcnemar", "nllT_diff",
                                                "nllT_diff_lo", "nllT_diff_hi"]]
          .to_string(index=False, float_format="%.4f"))
    if missing:
        print(f"\nnot yet complete: {missing}")


if __name__ == "__main__":
    main()
