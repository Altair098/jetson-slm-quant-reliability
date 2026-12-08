import argparse
import math

import numpy as np
import pandas as pd

from src.common import (QUANT_ORDER, REFERENCE, TABLES, Table, brier, ece, fit_temperature,
                        folds, load, nll, paired_bootstrap, scale, top2_gap)


def aurc(score, correct):
    order = np.argsort(-score, kind="stable")
    risk = np.cumsum(~correct[order]) / np.arange(1, len(order) + 1)
    return float(risk.mean())


def conformal_threshold(scores, alpha):
    n = len(scores)
    level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def lac_scores(p, y):
    return 1.0 - p[np.arange(len(y)), y]


def lac_sets(p, mask, qhat):
    return (1.0 - p <= qhat) & mask


def aps_cumulative(p, mask):
    order = np.argsort(-np.where(mask, p, -1.0), axis=1, kind="stable")
    sorted_p = np.take_along_axis(p, order, axis=1)
    cum_sorted = np.cumsum(sorted_p, axis=1)
    cum = np.empty_like(cum_sorted)
    np.put_along_axis(cum, order, cum_sorted, axis=1)
    return cum


def aps_scores(p, mask, y):
    return aps_cumulative(p, mask)[np.arange(len(y)), y]


def aps_sets(p, mask, qhat):
    return (aps_cumulative(p, mask) <= qhat) & mask


def set_stats(sets, y, prefix):
    size = sets.sum(axis=1)
    covered = sets[np.arange(len(y)), y]
    single = size == 1
    return {f"{prefix}_cov": covered.mean(), f"{prefix}_size": size.mean(),
            f"{prefix}_single": single.mean(),
            f"{prefix}_single_acc": covered[single].mean() if single.any() else np.nan,
            f"{prefix}_empty": (size == 0).mean()}


def evaluate_quant(model, quant, dataset, alpha, coverage):
    test = load(model, quant, dataset)
    if test is None:
        return None
    fit = load(model, quant, dataset, "fit") or {}
    ref_quant = REFERENCE[model]
    ref_test = load(model, ref_quant, dataset) or {}
    ref_fit = load(model, ref_quant, dataset, "fit") or {}

    pooled = {k: [] for k in ("raw", "own", "ref", "y", "mask", "lac", "aps", "keep")}
    temps, ref_temps, protocol = [], [], None
    for fit_q, eval_q, protocol in folds(test, list(fit)):
        own_src = fit if protocol == "fit" else test
        ref_src = ref_fit if protocol == "fit" else ref_test
        f = Table(own_src, fit_q)
        e = Table(test, eval_q)
        t = fit_temperature(f.p, f.mask, f.y)
        temps.append(t)
        pf = scale(f.p, f.mask, t)
        pe = scale(e.p, e.mask, t)

        if ref_src and all(q in ref_src for q in fit_q):
            r = Table(ref_src, fit_q)
            t_ref = fit_temperature(r.p, r.mask, r.y)
        else:
            t_ref = np.nan
        ref_temps.append(t_ref)
        pr = scale(e.p, e.mask, t_ref) if np.isfinite(t_ref) else np.full_like(e.p, np.nan)

        tau = float(np.quantile(top2_gap(pf), 1.0 - coverage))
        q_lac = conformal_threshold(lac_scores(pf, f.y), alpha)
        q_aps = conformal_threshold(aps_scores(pf, f.mask, f.y), alpha)

        pooled["raw"].append(e.p)
        pooled["own"].append(pe)
        pooled["ref"].append(pr)
        pooled["y"].append(e.y)
        pooled["mask"].append(e.mask)
        pooled["lac"].append(lac_sets(pe, e.mask, q_lac))
        pooled["aps"].append(aps_sets(pe, e.mask, q_aps))
        pooled["keep"].append(top2_gap(pe) >= tau)

    width = max(a.shape[1] for a in pooled["raw"])
    for key in ("raw", "own", "ref", "mask", "lac", "aps"):
        fill = False if pooled[key][0].dtype == bool else 0.0
        pooled[key] = [np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=fill)
                       for a in pooled[key]]
    raw, own, ref, y, mask, lac, aps, keep = (np.concatenate(pooled[k]) for k in
                                              ("raw", "own", "ref", "y", "mask", "lac", "aps", "keep"))
    correct = raw.argmax(axis=1) == y
    lo, hi = paired_bootstrap(ece, raw, own, y)

    row = {"quant": quant, "protocol": protocol, "n": len(y), "acc": correct.mean(),
           "T": float(np.mean(temps)), "T_ref": float(np.mean(ref_temps)),
           "conf_raw": raw.max(axis=1).mean(), "conf_T": own.max(axis=1).mean(),
           "ece_raw": ece(raw, y), "ece_T": ece(own, y),
           "ece_Tref": ece(ref, y) if np.isfinite(ref).all() else np.nan,
           "d_ece_lo": lo, "d_ece_hi": hi,
           "nll_raw": nll(raw, y), "nll_T": nll(own, y),
           "brier_raw": brier(raw, y), "brier_T": brier(own, y),
           "aurc_msp": aurc(raw.max(axis=1), correct), "aurc_gap": aurc(top2_gap(own), correct),
           "sel_cov": keep.mean(), "sel_acc": correct[keep].mean() if keep.any() else np.nan}
    row.update(set_stats(lac, y, "lac"))
    row.update(set_stats(aps, y, "aps"))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--coverage", type=float, default=0.8)
    args = ap.parse_args()

    rows = [r for q in QUANT_ORDER
            if (r := evaluate_quant(args.model, q, args.dataset, args.alpha, args.coverage))]
    if not rows:
        raise SystemExit(f"no result files for {args.model} {args.dataset}")
    df = pd.DataFrame(rows)

    TABLES.mkdir(parents=True, exist_ok=True)
    out = TABLES / f"e2_{args.model}_{args.dataset}.csv"
    df.to_csv(out, index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(f"{args.model} {args.dataset}  alpha={args.alpha}  target coverage={args.coverage}\n")
    print("Calibration (lower is better; d_ece = ECE_raw - ECE_T, 95% CI)")
    print(df[["quant", "protocol", "n", "acc", "T", "T_ref", "conf_raw", "conf_T", "ece_raw",
              "ece_T", "ece_Tref", "d_ece_lo", "d_ece_hi", "nll_raw", "nll_T"]]
          .to_string(index=False, float_format="%.3f"))
    print("\nSelective answering and conformal sets")
    print(df[["quant", "aurc_msp", "aurc_gap", "sel_cov", "sel_acc", "lac_cov", "lac_size",
              "lac_single", "lac_single_acc", "aps_cov", "aps_size"]]
          .to_string(index=False, float_format="%.3f"))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
