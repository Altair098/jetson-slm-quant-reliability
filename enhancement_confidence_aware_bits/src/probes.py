"""Steps 3-4: probe metrics, the two pre-registered scores, and greedy bit allocation.

FIT data only (ARC fit + CSQA fit, 799 questions). TEST files are never opened here.

  probes.py metrics LABEL   -> print the fit metrics of one scored configuration
  probes.py analyze         -> results/tables/probes.csv, results/tables/allocation.json,
                               figures/probe_sensitivity.png

Scores (fixed in config.yaml before any probe ran; raw probabilities, equal weights):
  gain_JSD  = (JSD_B1 - JSD_probe) / delta_MB
  gain_CABA = [ (NLL_B1 - NLL_probe)/NLL_B1 + (ECE_B1 - ECE_probe)/ECE_B1 ] / delta_MB
"""
import argparse
import csv
import json

import numpy as np

from caba_config import (CFG, FIG_DIR, PROBES_DIR, TABLES_DIR, existing_f16_file, result_file,
                         rows_by_qid)
from src.common import Table, ece, nll          # paper's metrics
from src.e1_analyze import jsd                   # paper's JSD (base 2)

PRE = CFG["preregistration"]
FIT_SETS = PRE["fit_sets"]
N_GROUPS = CFG["n_blocks"] // PRE["group_size"]
MANIFEST = TABLES_DIR.parent.parent / "models" / "MANIFEST.csv"


def pad(a, width):
    return np.pad(a, ((0, 0), (0, width - a.shape[1])))


def pooled_tables(label, directory=PROBES_DIR):
    """Option probabilities of LABEL and of F16 on the fit sets, aligned and pooled."""
    p_parts, r_parts, y_parts = [], [], []
    for split in FIT_SETS:
        rows = rows_by_qid(result_file(directory, label, split))
        ref = rows_by_qid(existing_f16_file(split))
        qids = sorted(set(rows) & set(ref))
        if len(qids) != len(ref):
            raise SystemExit(f"{label} {split}: {len(qids)} of {len(ref)} questions present")
        t, r = Table(rows, qids), Table(ref, qids)
        p_parts.append(t.p)
        r_parts.append(r.p)
        y_parts.append(t.y)
    width = max(a.shape[1] for a in p_parts)
    p = np.concatenate([pad(a, width) for a in p_parts])
    r = np.concatenate([pad(a, width) for a in r_parts])
    return p, r, np.concatenate(y_parts)


def fit_metrics(label, directory=PROBES_DIR):
    p, r, y = pooled_tables(label, directory)
    return {"n": len(y), "acc": float((p.argmax(1) == y).mean()), "nll": nll(p, y),
            "ece": ece(p, y, CFG["evaluation"]["ece_bins"]), "jsd": jsd(p, r)}


def manifest_bytes():
    with MANIFEST.open() as f:
        return {row["label"]: int(row["bytes"]) for row in csv.DictReader(f)}


def greedy(scores, deltas, base_bytes, budget_bytes):
    """Pre-registered greedy rule: decreasing score; skip a group that does not fit."""
    order = sorted(range(N_GROUPS), key=lambda g: (-scores[g], g))
    chosen, size = [], base_bytes
    for g in order:
        if size + deltas[g] <= budget_bytes:
            chosen.append(g)
            size += deltas[g]
    return sorted(chosen), order, size


def analyze():
    sizes = manifest_bytes()
    b1 = fit_metrics("B1")
    rows, deltas, gains = [], {}, {"jsd": {}, "caba": {}}
    for g in range(N_GROUPS):
        label = f"P{g:02d}"
        m = fit_metrics(label)
        delta_b = sizes[label] - sizes["B1"]
        delta_mb = delta_b / 1e6
        deltas[g] = delta_b
        gains["jsd"][g] = (b1["jsd"] - m["jsd"]) / delta_mb
        gains["caba"][g] = ((b1["nll"] - m["nll"]) / b1["nll"]
                            + (b1["ece"] - m["ece"]) / b1["ece"]) / delta_mb
        rows.append({"label": label, "group": g, "blocks": f"{2 * g}-{2 * g + 1}",
                     **{k: m[k] for k in ("acc", "nll", "ece", "jsd")},
                     "delta_mb": delta_mb, "gain_jsd": gains["jsd"][g],
                     "gain_caba": gains["caba"][g]})
    for key in ("jsd", "caba"):                     # ranks, 1 = most valuable
        order = sorted(range(N_GROUPS), key=lambda g: (-gains[key][g], g))
        for rank, g in enumerate(order, 1):
            rows[g][f"rank_{key}"] = rank

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with (TABLES_DIR / "probes.csv").open("w", newline="") as f:
        fields = ["label", "group", "blocks", "acc", "nll", "ece", "jsd", "delta_mb",
                  "gain_jsd", "gain_caba", "rank_jsd", "rank_caba"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerow({"label": "B1", "group": "", "blocks": "none",
                    **{k: b1[k] for k in ("acc", "nll", "ece", "jsd")}, "delta_mb": 0.0})
        w.writerows(rows)

    budgets = {"T1": sizes["B2"], "T2": (sizes["B1"] + sizes["B2"]) / 2}
    alloc = {"budgets_bytes": budgets, "b1_bytes": sizes["B1"], "b1_fit": b1}
    for key in ("jsd", "caba"):
        alloc[key] = {}
        for name, budget in budgets.items():
            groups, order, size = greedy(gains[key], deltas, sizes["B1"], budget)
            alloc[key][name] = {"groups": groups, "order": order,
                                "blocks": [b for g in groups for b in (2 * g, 2 * g + 1)],
                                "predicted_bytes": size, "budget_bytes": budget}
    (TABLES_DIR / "allocation.json").write_text(json.dumps(alloc, indent=1))
    figure(rows, b1)
    for key in ("jsd", "caba"):
        for name in budgets:
            a = alloc[key][name]
            print(f"{key.upper():4s} {name}: groups {a['groups']} -> "
                  f"{a['predicted_bytes'] / 1e6:.1f} MB (budget {a['budget_bytes'] / 1e6:.1f})")


def figure(rows, b1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.arange(N_GROUPS)
    labels = [r["blocks"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.0))
    for ax, key, title, color in ((axes[0], "gain_jsd", "JSD score (published style)", "#8c8c8c"),
                                  (axes[1], "gain_caba", "CABA score (NLL + ECE)", "#1f5fa8")):
        ax.bar(x, [r[key] for r in rows], color=color)
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, labels, rotation=60, fontsize=7)
        ax.set_xlabel("transformer blocks upgraded to Q4_K")
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("gain per MB (fit split)")
    fig.tight_layout()
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "probe_sensitivity.png", dpi=200)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("metrics")
    m.add_argument("label")
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.cmd == "metrics":
        print(json.dumps(fit_metrics(args.label), indent=1))
    else:
        analyze()


if __name__ == "__main__":
    main()
