"""Step 6-7: final metrics on the TEST splits, completeness checks, tables and figures.

Choices that need fitting (temperature T, conformal threshold) use the FIT split
(ARC/CSQA) or two-fold cross-fitting on MMLU via src.common.folds(), exactly like the
paper's reliability.evaluate_quant(). Nothing here feeds back into model construction.

  evaluate.py check   -> completeness of every result file (exit 1 if anything is wrong)
  evaluate.py report  -> results/tables/main_results.csv, per_dataset.csv, comparisons.csv,
                         main_results.tex, figures/size_vs_accuracy.png, size_vs_ece.png
"""
import argparse
import csv
import json
import sys

import numpy as np
import pandas as pd

from caba_config import (CFG, FIG_DIR, MODELS_DIR, PROBS_DIR, TABLES_DIR, existing_f16_file,
                         questions_file, read_jsonl, result_file, rows_by_qid)
from src.common import (Table, brier, ece, fit_temperature, folds, mcnemar, nll,   # paper
                        paired_bootstrap, scale)
from src.e1_analyze import acc_ci, jsd                                              # paper
from src.reliability import conformal_threshold, lac_scores, lac_sets, set_stats    # paper

EV = CFG["evaluation"]
TEST_SETS = EV["test_sets"]
FIT_SETS = EV["fit_sets_for_temperature"]
FIT_OF = {"arc": "arc-fit", "csqa": "csqa-fit", "boolq": "boolq-fit", "mmlu": None}
CONFIGS = CFG["final_configs"]
ALLOC = CFG["allocated"]
NAMES = {"arc": "ARC", "csqa": "CSQA", "mmlu": "MMLU", "boolq": "BoolQ"}
DISPLAY = {"Cpos": "C+"}
# key comparisons (A, B): the main equal-size tests, N1 vs Q3_K_M, and everything vs B1
KEY_PAIRS = [("N1", "J1"), ("N2", "J2"), ("N1", "B2")]


def file_label(config):
    """N1 is the same file as J1 (identical groups), so it reads J1's results."""
    return ALLOC.get(config, {}).get("same_file_as", config)


def probs_file(config, split):
    return result_file(PROBS_DIR, file_label(config), split)


def available_configs():
    return [c for c in CONFIGS if all(probs_file(c, s).exists() for s in TEST_SETS + FIT_SETS)]


# --------------------------------------------------------------------- completeness check
def check_file(path, split, need_energy):
    expected = {q["qid"] for q in read_jsonl(questions_file(split))}
    rows = read_jsonl(path)
    qids = [r["qid"] for r in rows]
    problems = []
    if len(qids) != len(set(qids)):
        problems.append(f"{len(qids) - len(set(qids))} duplicate questions")
    if set(qids) != expected:
        problems.append(f"{len(expected - set(qids))} missing, {len(set(qids) - expected)} extra")
    if need_energy:
        no_e = sum("net_energy_j" not in r for r in rows)
        if no_e:
            problems.append(f"{no_e} rows without energy")
        idles = {round(r["idle_in_w"], 6) for r in rows if "idle_in_w" in r}
        if len(idles) > 1:
            problems.append(f"{len(idles)} different idle baselines (resumed run)")
    return len(rows), problems


def check(configs):
    bad = False
    for c in configs:
        for split in TEST_SETS + FIT_SETS:
            path = probs_file(c, split)
            if not path.exists():
                print(f"MISSING {path.name}")
                bad = True
                continue
            n, problems = check_file(path, split, need_energy=split in TEST_SETS)
            status = "OK" if not problems else "PROBLEM: " + "; ".join(problems)
            bad |= bool(problems)
            print(f"{c:5s} {path.name:30s} {n:5d} rows  {status}")
    return not bad


# --------------------------------------------------------------------------- metrics
def pad(a, width, fill):
    return np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=fill)


def calibrated(test, fit):
    """Temperature-scale and build LAC sets like reliability.evaluate_quant().
    The question order depends only on the question ids, so arrays of two
    configurations on the same split are aligned (needed for paired bootstraps)."""
    parts = {k: [] for k in ("raw", "own", "y", "mask", "lac")}
    temps = []
    for fit_q, eval_q, protocol in folds(test, list(fit)):
        src_rows = fit if protocol == "fit" else test
        f, e = Table(src_rows, fit_q), Table(test, eval_q)
        t = fit_temperature(f.p, f.mask, f.y)
        temps.append(t)
        pf, pe = scale(f.p, f.mask, t), scale(e.p, e.mask, t)
        q_lac = conformal_threshold(lac_scores(pf, f.y), EV["alpha"])
        parts["raw"].append(e.p)
        parts["own"].append(pe)
        parts["y"].append(e.y)
        parts["mask"].append(e.mask)
        parts["lac"].append(lac_sets(pe, e.mask, q_lac))
    width = max(a.shape[1] for a in parts["raw"])
    out = {}
    for k, arrs in parts.items():
        if k == "y":
            out[k] = np.concatenate(arrs)
        else:
            fill = False if arrs[0].dtype == bool else 0.0
            out[k] = np.concatenate([pad(a, width, fill) for a in arrs])
    return out, temps, protocol


def model_mb():
    with (MODELS_DIR / "MANIFEST.csv").open() as f:
        return {r["label"]: float(r["mb"]) for r in csv.DictReader(f)}


def dataset_metrics(config, split, sizes):
    test = rows_by_qid(probs_file(config, split))
    fit_split = FIT_OF[split]
    fit = rows_by_qid(probs_file(config, fit_split)) if fit_split else {}
    qids = sorted(test)
    t = Table(test, qids)
    ok = t.p.argmax(1) == t.y
    lo, hi = acc_ci(ok, EV["bootstrap_n"], EV["bootstrap_seed"])
    ref = rows_by_qid(existing_f16_file(split))
    r = Table(ref, qids)
    cal, temps, protocol = calibrated(test, fit)
    lac = set_stats(cal["lac"], cal["y"], "lac")
    net = t.net_energy
    row = {"config": config, "dataset": split, "n": len(qids),
           "size_mb": sizes[file_label(config)],
           "acc": ok.mean(), "acc_lo": lo, "acc_hi": hi,
           "ece_raw": ece(t.p, t.y, EV["ece_bins"]), "nll_raw": nll(t.p, t.y),
           "brier_raw": brier(t.p, t.y), "mean_conf": t.p.max(1).mean(),
           "T": float(np.mean(temps)), "t_protocol": protocol,
           "ece_T": ece(cal["own"], cal["y"], EV["ece_bins"]), "nll_T": nll(cal["own"], cal["y"]),
           "agree_f16": (t.p.argmax(1) == r.p.argmax(1)).mean(), "jsd_f16": jsd(t.p, r.p),
           "lac_cov": lac["lac_cov"], "lac_size": lac["lac_size"],
           "ms_mean": np.nanmean(t.wall_ms), "net_j": np.nanmean(net),
           "net_j_per_correct": np.nansum(net) / max(ok.sum(), 1)}
    return row, {"ok": ok, "own": cal["own"], "y_cal": cal["y"]}


def acc_metric(ok, _y):
    return ok.mean()


def compare(a, b, store, splits):
    """Exact McNemar on correctness + paired bootstrap CIs (1000, seed 0) for the
    accuracy difference and the NLL-after-scaling difference (A minus B)."""
    ka = np.concatenate([store[(a, s)]["ok"] for s in splits])
    kb = np.concatenate([store[(b, s)]["ok"] for s in splits])
    pa = [store[(a, s)]["own"] for s in splits]
    pb = [store[(b, s)]["own"] for s in splits]
    width = max(x.shape[1] for x in pa + pb)
    pa = np.concatenate([pad(x, width, 0.0) for x in pa])
    pb = np.concatenate([pad(x, width, 0.0) for x in pb])
    y = np.concatenate([store[(a, s)]["y_cal"] for s in splits])
    assert (y == np.concatenate([store[(b, s)]["y_cal"] for s in splits])).all()
    alo, ahi = paired_bootstrap(acc_metric, ka, kb, np.zeros(len(ka)), EV["bootstrap_n"],
                                EV["bootstrap_seed"])
    nlo, nhi = paired_bootstrap(nll, pa, pb, y, EV["bootstrap_n"], EV["bootstrap_seed"])
    return {"a": DISPLAY.get(a, a), "b": DISPLAY.get(b, b),
            "dataset": splits[0] if len(splits) == 1 else "all3_pooled", "n": len(ka),
            "acc_a": ka.mean(), "acc_b": kb.mean(), "acc_diff": ka.mean() - kb.mean(),
            "acc_diff_lo": alo, "acc_diff_hi": ahi,
            "a_only_correct": int((ka & ~kb).sum()), "b_only_correct": int((~ka & kb).sum()),
            "p_mcnemar": mcnemar(ka, kb),
            "nllT_diff": nll(pa, y) - nll(pb, y), "nllT_diff_lo": nlo, "nllT_diff_hi": nhi,
            "identical_file": file_label(a) == file_label(b)}


def report():
    configs = available_configs()
    missing = [c for c in CONFIGS if c not in configs]
    if missing:
        print(f"note: not (yet) complete: {missing}")
    if not check(configs):
        sys.exit("completeness check failed; not writing the report")
    sizes = model_mb()
    rows, store = [], {}
    for c in configs:
        for split in TEST_SETS:
            row, s = dataset_metrics(c, split, sizes)
            rows.append(row)
            store[(c, split)] = s
    per = pd.DataFrame(rows)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    per.to_csv(TABLES_DIR / "per_dataset.csv", index=False, float_format="%.6f")

    # one row per configuration: unweighted mean over the test sets
    agg = per.groupby("config", sort=False).agg(
        size_mb=("size_mb", "first"), acc_mean=("acc", "mean"), ece_raw_mean=("ece_raw", "mean"),
        ece_T_mean=("ece_T", "mean"), nll_raw_mean=("nll_raw", "mean"),
        nll_T_mean=("nll_T", "mean"), brier_raw_mean=("brier_raw", "mean"),
        conf_mean=("mean_conf", "mean"),
        agree_f16_mean=("agree_f16", "mean"), jsd_f16_mean=("jsd_f16", "mean"),
        lac_cov_mean=("lac_cov", "mean"), lac_size_mean=("lac_size", "mean"),
        ms_mean=("ms_mean", "mean"), net_j_mean=("net_j", "mean"),
        net_j_per_correct_mean=("net_j_per_correct", "mean")).reset_index()
    for metric in ("acc", "ece_raw", "ece_T", "nll_T"):
        wide = per.pivot(index="config", columns="dataset", values=metric)
        agg = agg.join(wide.add_prefix(f"{metric}_"), on="config")
    agg["q4k_groups"] = agg["config"].map(groups_of)
    agg["display"] = agg["config"].map(lambda c: DISPLAY.get(c, c))
    agg.to_csv(TABLES_DIR / "main_results.csv", index=False, float_format="%.6f")

    pairs = [p for p in KEY_PAIRS if p[0] in configs and p[1] in configs]
    pairs += [(c, "B1") for c in configs if c != "B1"]
    comp = []
    for a, b in pairs:
        for splits in [[s] for s in TEST_SETS] + [TEST_SETS]:
            comp.append(compare(a, b, store, splits))
    comp = pd.DataFrame(comp)
    comp.to_csv(TABLES_DIR / "comparisons.csv", index=False, float_format="%.6f")
    latex(agg)
    figures(per)
    pd.set_option("display.width", 250)
    print(agg.drop(columns=[c for c in agg.columns if c.startswith(("ece_raw_", "ece_T_",
                                                                     "nll_T_"))])
          .to_string(index=False, float_format="%.3f"))
    print(comp[comp.dataset == "all3_pooled"].to_string(index=False, float_format="%.4f"))


def groups_of(config):
    a = ALLOC.get(config)
    if not a:
        return ""
    name = "allocation_amended.json" if a.get("source") == "amended" else "allocation.json"
    alloc = json.loads((TABLES_DIR / name).read_text())
    return " ".join(map(str, alloc[a["score"]][a["budget"]]["groups"]))


def latex(agg):
    """booktabs table: one row per configuration."""
    sets = " / ".join(NAMES[s] for s in TEST_SETS)
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Confidence-aware bit allocation on Qwen2.5-1.5B-Instruct, Jetson Orin Nano "
        r"(b5050 runtime; every file made by the same quantizer from the F16 model). Accuracy per "
        rf"test set ({sets}); ECE (raw / after temperature scaling) and NLL after scaling are "
        r"unweighted means over the test sets; latency and net energy are means per question. "
        r"J = JSD allocation (published style); N = CABA-NLL (post hoc); "
        r"C+ = pre-registered CABA-raw score, positive-only rule (post hoc). N1 is the same file "
        r"as J1.}",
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
    (TABLES_DIR / "main_results.tex").write_text("\n".join(lines) + "\n")


def style_of(config):
    """B = grey circles (imatrix hollow), J = orange squares, N = blue diamonds, C+ = red x."""
    if config.startswith("B"):
        hollow = config in ("B3", "B5")
        return dict(color="#8c8c8c", marker="o", mfc="white" if hollow else "#8c8c8c", ms=6,
                    ls="none")
    color, marker = {"J": ("#d9822b", "s"), "N": ("#1f5fa8", "D"), "C": ("#c0392b", "X")}[config[0]]
    return dict(color=color, marker=marker, mfc=color, ms=6, ls="none")


def figures(per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for metric, fname, ylabel in (("acc", "size_vs_accuracy.png", "Accuracy (test)"),
                                  ("ece_raw", "size_vs_ece.png", "ECE, raw (test)")):
        fig, axes = plt.subplots(1, len(TEST_SETS), figsize=(4 * len(TEST_SETS), 3.4))
        for ax, split in zip(np.atleast_1d(axes), TEST_SETS):
            d = per[per.dataset == split]
            for _, r in d.iterrows():
                c = r["config"]
                if c == "N1":          # same file as J1: drawn as a diamond on J1's point
                    ax.plot(r["size_mb"], r[metric], **{**style_of(c), "mfc": "none", "ms": 10})
                    continue
                ax.plot(r["size_mb"], r[metric], **style_of(c))
                ax.annotate(DISPLAY.get(c, c), (r["size_mb"], r[metric]), xytext=(4, 3),
                            textcoords="offset points", fontsize=7)
            ax.set_title(NAMES[split], fontsize=9, loc="left")
            ax.set_xlabel("file size (MB)")
            ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
        handles = [plt.Line2D([], [], **style_of(c)) for c in ("B1", "B3", "J1", "N2", "Cpos")]
        fig.legend(handles, ["baseline", "baseline + imatrix", "JSD allocation (J)",
                             "CABA-NLL allocation (N; N1 = J1)", "CABA-raw, positive-only (C+)"],
                   loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / fname, dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "report"])
    args = ap.parse_args()
    if args.cmd == "check":
        sys.exit(0 if check(available_configs()) else 1)
    report()


if __name__ == "__main__":
    main()
