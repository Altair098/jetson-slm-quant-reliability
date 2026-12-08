"""Checks requested before step 5 (fit data only; TEST files are never opened here).

  checks.py types            -> 1. tensor-type diff of B1R/P01/P11/PALL vs B1, SHA256 check
  checks.py stats            -> 3. McNemar + NLL bootstrap CI vs B1 for chosen groups
                                4. mean confidence, NLL/ECE after 2-fold cross-fitted temperature
                                   scaling, CABA-TS ranks, Kendall tau between rankings
                                5. allocations under the amended rule (positive gain only)
Outputs: results/tables/check_types.csv, check_noise.csv, check_confidence.csv,
         allocation_amended.json
"""
import argparse
import csv
import json
import sys
import types

import numpy as np
from scipy.stats import kendalltau

from caba_config import CFG, MODELS_DIR, P, PROBES_DIR, TABLES_DIR, model_file
from probes import N_GROUPS, fit_metrics, greedy, manifest_bytes, pad
from caba_config import existing_f16_file, result_file, rows_by_qid
from src.common import Table, ece, fit_temperature, folds, mcnemar, nll, paired_bootstrap, scale

FIT_SETS = CFG["preregistration"]["fit_sets"]


# ------------------------------------------------------------------- 1. tensor types
def tensor_types(path):
    """{tensor name: ggml type name} read with llama.cpp's own gguf-py."""
    sys.modules.setdefault("yaml", types.ModuleType("yaml"))   # only used by metadata helpers
    sys.path.insert(0, str(P["new_llama"] / "gguf-py"))
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    return {t.name: t.tensor_type.name for t in reader.tensors}


def check_types(labels):
    b1 = tensor_types(model_file("B1"))
    rows = []
    for label in labels:
        other = tensor_types(model_file(label))
        assert set(other) == set(b1), f"{label}: tensor names differ from B1"
        diffs = [(n, b1[n], other[n]) for n in sorted(b1) if b1[n] != other[n]]
        blocks = sorted({int(n.split(".")[1]) for n, _, _ in diffs if n.startswith("blk.")})
        non_block = [n for n, _, _ in diffs if not n.startswith("blk.")]
        to_q4k = all(new == "Q4_K" for _, _, new in diffs)
        print(f"{label}: {len(diffs)} of {len(b1)} tensors differ from B1; blocks {blocks}; "
              f"all raised to Q4_K: {to_q4k}; non-block tensors changed: {non_block or 'none'}")
        for n, old, new in diffs:
            rows.append({"label": label, "tensor": n, "type_B1": old, "type_probe": new})
        if not diffs:
            rows.append({"label": label, "tensor": "(none)", "type_B1": "", "type_probe": ""})
    with (TABLES_DIR / "check_types.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "tensor", "type_B1", "type_probe"])
        w.writeheader()
        w.writerows(rows)
    print("token_embd / output in B1:", b1["token_embd.weight"], "/", b1["output.weight"])


# -------------------------------------------------------- pooled fit data with masks
def pooled(label):
    """Pooled fit-set arrays: p, mask, y and keys (split:qid), aligned to F16's qids."""
    ps, ms, ys, keys = [], [], [], []
    for split in FIT_SETS:
        rows = rows_by_qid(result_file(PROBES_DIR, label, split))
        qids = sorted(rows_by_qid(existing_f16_file(split)))
        t = Table(rows, qids)
        ps.append(t.p)
        ms.append(t.mask)
        ys.append(t.y)
        keys += [f"{split}:{q}" for q in qids]
    width = max(a.shape[1] for a in ps)
    p = np.concatenate([pad(a, width) for a in ps])
    mask = np.concatenate([np.pad(a, ((0, 0), (0, width - a.shape[1]))) for a in ms])
    return p, mask, np.concatenate(ys), keys


def cross_fitted(p, mask, y, keys):
    """2-fold cross-fitting with the paper's folds(): T fitted on one half, applied to the other."""
    index = {k: i for i, k in enumerate(keys)}
    out = np.zeros_like(p)
    temps = []
    for fit_k, eval_k, _ in folds(keys, []):          # no fit split -> 2 crc32 folds
        fi = [index[k] for k in fit_k]
        ei = [index[k] for k in eval_k]
        t = fit_temperature(p[fi], mask[fi], y[fi])
        temps.append(t)
        out[ei] = scale(p[ei], mask[ei], t)
    return out, temps


def stats(noise_groups):
    labels = ["B1"] + [f"P{g:02d}" for g in range(N_GROUPS)]
    data = {lab: pooled(lab) for lab in labels}
    b1_p, b1_mask, y, keys = data["B1"]
    b1_ok = b1_p.argmax(1) == y

    # 3. noise check
    noise = []
    for g in noise_groups:
        p = data[f"P{g:02d}"][0]
        ok = p.argmax(1) == y
        lo, hi = paired_bootstrap(nll, p, b1_p, y)          # n=1000, seed 0 (paper default)
        noise.append({"group": g, "blocks": f"{2 * g}-{2 * g + 1}",
                      "acc_probe": ok.mean(), "acc_B1": b1_ok.mean(),
                      "probe_only_correct": int((ok & ~b1_ok).sum()),
                      "B1_only_correct": int((~ok & b1_ok).sum()),
                      "p_mcnemar": mcnemar(ok, b1_ok),
                      "nll_diff": nll(p, y) - nll(b1_p, y), "nll_diff_lo": lo, "nll_diff_hi": hi})
    write_csv("check_noise.csv", noise)

    # 4. confidence effect
    sizes = manifest_bytes()
    conf = []
    base = None
    for lab in labels:
        p, mask, _, _ = data[lab]
        pt, temps = cross_fitted(p, mask, y, keys)
        row = {"label": lab, "mean_conf": p.max(1).mean(), "acc": (p.argmax(1) == y).mean(),
               "nll_raw": nll(p, y), "ece_raw": ece(p, y), "T_fold1": temps[0],
               "T_fold2": temps[1], "nll_ts": nll(pt, y), "ece_ts": ece(pt, y)}
        if lab == "B1":
            base = row
        else:
            g = int(lab[1:])
            d_mb = (sizes[lab] - sizes["B1"]) / 1e6
            m = fit_metrics(lab)
            row["gain_jsd"] = (fit_metrics("B1")["jsd"] - m["jsd"]) / d_mb
            row["gain_caba"] = ((base["nll_raw"] - row["nll_raw"]) / base["nll_raw"]
                                + (base["ece_raw"] - row["ece_raw"]) / base["ece_raw"]) / d_mb
            row["gain_caba_ts"] = ((base["nll_ts"] - row["nll_ts"]) / base["nll_ts"]
                                   + (base["ece_ts"] - row["ece_ts"]) / base["ece_ts"]) / d_mb
            # CABA-NLL (amendment A4): NLL after cross-fitted temperature scaling only
            row["gain_caba_nll"] = (base["nll_ts"] - row["nll_ts"]) / base["nll_ts"] / d_mb
            row["group"] = g
        conf.append(row)
    probes = [r for r in conf if r["label"] != "B1"]
    for key in ("gain_jsd", "gain_caba", "gain_caba_ts", "gain_caba_nll"):
        order = sorted(probes, key=lambda r: (-r[key], r["group"]))
        for rank, r in enumerate(order, 1):
            r["rank_" + key[5:]] = rank
    write_csv("check_confidence.csv", conf)
    taus = {}
    for a, b in (("jsd", "caba"), ("jsd", "caba_ts"), ("caba", "caba_ts"), ("jsd", "caba_nll"),
                 ("caba", "caba_nll")):
        tau, pval = kendalltau([r["rank_" + a] for r in probes], [r["rank_" + b] for r in probes])
        taus[f"{a}_vs_{b}"] = {"tau": tau, "p": pval}

    # 5. amended allocation rule: positive gain only, stop when none left
    budgets = {"T1": sizes["B2"], "T2": (sizes["B1"] + sizes["B2"]) / 2}
    deltas = {r["group"]: sizes[r["label"]] - sizes["B1"] for r in probes}
    amended = {"rule": "add only groups with gain > 0, in decreasing gain order, while the file "
                       "stays <= budget; stop when no positive-gain group is left",
               "kendall_tau": taus}
    for key in ("jsd", "caba", "caba_ts", "caba_nll"):
        gains = {r["group"]: r["gain_" + key] for r in probes}
        positive = {g: v for g, v in gains.items() if v > 0}
        amended[key] = {}
        for name, budget in budgets.items():
            masked = {g: (gains[g] if g in positive else -np.inf) for g in gains}
            chosen, _, size = greedy(masked, {g: (deltas[g] if g in positive else 10**12)
                                              for g in gains}, sizes["B1"], budget)
            amended[key][name] = {"groups": chosen, "predicted_bytes": size,
                                  "budget_bytes": budget, "n_positive": len(positive)}
    (TABLES_DIR / "allocation_amended.json").write_text(json.dumps(amended, indent=1))
    return noise, conf, taus, amended


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (TABLES_DIR / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["types", "stats"])
    ap.add_argument("--labels", nargs="+", default=["B1R", "P01", "P11", "PALL"])
    ap.add_argument("--groups", nargs="+", type=int, default=[1, 6, 8, 11])
    args = ap.parse_args()
    if args.cmd == "types":
        check_types(args.labels)
    else:
        noise, conf, taus, amended = stats(args.groups)
        print(json.dumps({"noise": noise, "taus": taus,
                          "amended": {k: amended[k] for k in ("jsd", "caba", "caba_ts", "caba_nll")}},
                         indent=1, default=float))


if __name__ == "__main__":
    main()
