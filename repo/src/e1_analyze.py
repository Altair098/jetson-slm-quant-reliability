import argparse

import numpy as np
import pandas as pd

from src.common import TABLES, Table, brier, ece, load, mcnemar, nll

LABELS = ["Q8_0", "Q2_K", "Q2_K-laptop", "Q2_K-imx-rand", "Q2_K-imx-doubt",
          "Q3_K_M", "Q3_K_M-laptop", "Q3_K_M-imx-rand", "Q3_K_M-imx-doubt"]


def jsd(p, q):
    m = (p + q) / 2

    def kl(a, b):
        safe_a = np.where(a > 0, a, 1.0)
        safe_b = np.where(b > 0, b, 1.0)
        return np.where(a > 0, a * np.log2(safe_a / safe_b), 0.0).sum(axis=1)

    return float((0.5 * kl(p, m) + 0.5 * kl(q, m)).mean())


def acc_ci(correct, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(correct)
    boots = [correct[rng.integers(0, m, m)].mean() for _ in range(n)]
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def compare(a_rows, b_rows):
    qids = sorted(set(a_rows) & set(b_rows))
    a, b = Table(a_rows, qids), Table(b_rows, qids)
    a_ok, b_ok = a.p.argmax(1) == a.y, b.p.argmax(1) == b.y
    return a_ok.mean() - b_ok.mean(), mcnemar(a_ok, b_ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--dataset", default="arc")
    args = ap.parse_args()

    runs = {lab: r for lab in LABELS
            if (r := load(args.model, lab, args.dataset, device="cpu")) is not None}
    if "Q8_0" not in runs:
        raise SystemExit("reference Q8_0 (cpu) not found")
    ref = runs["Q8_0"]

    rows = []
    for lab, res in runs.items():
        qids = sorted(set(res) & set(ref))
        t, r = Table(res, qids), Table(ref, qids)
        ok = t.p.argmax(1) == t.y
        lo, hi = acc_ci(ok)
        row = {"quant": lab, "n": len(qids), "acc": ok.mean(), "acc_lo": lo, "acc_hi": hi,
               "ece": ece(t.p, t.y), "nll": nll(t.p, t.y), "brier": brier(t.p, t.y),
               "agree": (t.p.argmax(1) == r.p.argmax(1)).mean(), "jsd": jsd(t.p, r.p),
               "base": "", "d_acc_vs_base": np.nan, "mcnemar_p": np.nan,
               "d_acc_vs_rand": np.nan, "mcnemar_vs_rand": np.nan}
        bits = lab.split("-")[0]
        if lab.endswith("-laptop"):
            base = bits
        elif "-imx-" in lab:
            base = f"{bits}-laptop" if f"{bits}-laptop" in runs else bits
        else:
            base = None
        if base in runs:
            row["base"] = base
            row["d_acc_vs_base"], row["mcnemar_p"] = compare(res, runs[base])
        if lab.endswith("-imx-doubt") and f"{bits}-imx-rand" in runs:
            row["d_acc_vs_rand"], row["mcnemar_vs_rand"] = compare(res, runs[f"{bits}-imx-rand"])
        rows.append(row)
    df = pd.DataFrame(rows)

    cross = []
    for lab in ("Q8_0", "Q2_K", "Q3_K_M"):
        gpu = load(args.model, lab, args.dataset, device="gpu")
        if lab not in runs or gpu is None:
            continue
        qids = sorted(set(runs[lab]) & set(gpu))
        c, g = Table(runs[lab], qids), Table(gpu, qids)
        diff = np.abs(c.p - g.p).max(axis=1)
        cross.append({"quant": lab, "n": len(qids),
                      "same_answer": (c.p.argmax(1) == g.p.argmax(1)).mean(),
                      "mean_abs_dp": diff.mean(), "max_abs_dp": diff.max(),
                      "acc_cpu": (c.p.argmax(1) == c.y).mean(),
                      "acc_gpu": (g.p.argmax(1) == g.y).mean()})

    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"e1_{args.model}_{args.dataset}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(f"E1 {args.model} {args.dataset} (laptop CPU, reference Q8_0)\n")
    print(df.to_string(index=False, float_format="%.3f"))
    if cross:
        cdf = pd.DataFrame(cross)
        cdf.to_csv(TABLES / f"e1_cross_device_{args.model}_{args.dataset}.csv", index=False,
                   float_format="%.4f")
        print("\nSame model file, laptop CPU vs Jetson GPU")
        print(cdf.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
