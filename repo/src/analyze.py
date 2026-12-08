import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

QUANT_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_0", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]
LETTERS = "ABCDEFGH"
MODELS = Path(os.environ.get("MODELS_DIR", Path.home() / "tinyml" / "models"))


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["qid"]: r for r in map(json.loads, f)}


def model_size_mb(model, quant):
    if quant == "F16":
        path = MODELS / "fp16" / f"{model}-instruct-fp16.gguf"
    else:
        path = MODELS / "quant" / model / f"{model}-instruct-{quant}.gguf"
    return os.path.getsize(path) / 1e6 if path.exists() else float("nan")


def ece(conf, correct, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return total


def jsd(p, q):
    p, q = np.asarray(p), np.asarray(q)
    m = 0.5 * (p + q)
    def kl(a, b):
        a = np.clip(a, 1e-12, 1.0)
        return np.sum(a * np.log2(a / np.clip(b, 1e-12, 1.0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def per_question(rows):
    conf = np.array([max(r["probs"]) for r in rows])
    correct = np.array([r["correct"] for r in rows], dtype=float)
    gold = [LETTERS.index(r["gold"]) for r in rows]
    p_gold = np.array([r["probs"][g] for r, g in zip(rows, gold)])
    brier = np.array([
        sum((p - (1.0 if i == g else 0.0)) ** 2 for i, p in enumerate(r["probs"]))
        for r, g in zip(rows, gold)
    ])
    nll = -np.log(np.clip(p_gold, 1e-12, 1.0))
    return conf, correct, brier, nll


def bootstrap_ci(conf, correct, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    accs, eces = [], []
    for _ in range(n):
        idx = rng.integers(0, len(conf), len(conf))
        accs.append(correct[idx].mean())
        eces.append(ece(conf[idx], correct[idx]))
    return np.percentile(accs, [2.5, 97.5]), np.percentile(eces, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--reference", default="F16")
    args = parser.parse_args()

    files = {q: Path(f"results/probs/{args.model}_{q}_{args.dataset}_{args.device}.jsonl") for q in QUANT_ORDER}
    files = {q: p for q, p in files.items() if p.exists()}
    reference = load(files[args.reference]) if args.reference in files else None

    table = []
    for quant, path in files.items():
        data = load(path)
        qids = sorted(data)
        rows = [data[q] for q in qids]
        conf, correct, brier, nll = per_question(rows)
        acc_ci, ece_ci = bootstrap_ci(conf, correct)
        net = [r["net_energy_j"] for r in rows if "net_energy_j" in r]
        entry = {
            "quant": quant,
            "n": len(rows),
            "size_mb": model_size_mb(args.model, quant),
            "acc": correct.mean(), "acc_lo": acc_ci[0], "acc_hi": acc_ci[1],
            "conf": conf.mean(),
            "ece": ece(conf, correct), "ece_lo": ece_ci[0], "ece_hi": ece_ci[1],
            "brier": brier.mean(),
            "nll": nll.mean(),
            "ttft_ms": np.mean([r["ttft_ms"] for r in rows]),
            "net_j": np.mean(net) if net else float("nan"),
            "j_per_correct": sum(net) / correct.sum() if net and correct.sum() else float("nan"),
        }
        if reference:
            shared = [q for q in qids if q in reference]
            entry["agree"] = np.mean([data[q]["pred"] == reference[q]["pred"] for q in shared])
            entry["jsd"] = np.mean([jsd(data[q]["probs"], reference[q]["probs"]) for q in shared])
        table.append(entry)

    header = (f"{'quant':7s} {'n':>5s} {'MB':>7s} {'acc [95% CI]':>20s} {'conf':>6s} "
              f"{'ECE [95% CI]':>21s} {'Brier':>6s} {'NLL':>6s} {'agree':>6s} {'JSD':>7s} "
              f"{'ttft':>6s} {'net J':>6s} {'J/corr':>7s}")
    print(header)
    for e in table:
        print(f"{e['quant']:7s} {e['n']:5d} {e['size_mb']:7.1f} "
              f"{e['acc']:.3f} [{e['acc_lo']:.3f},{e['acc_hi']:.3f}] {e['conf']:6.3f} "
              f"{e['ece']:.3f} [{e['ece_lo']:.3f},{e['ece_hi']:.3f}] {e['brier']:6.3f} {e['nll']:6.3f} "
              f"{e.get('agree', float('nan')):6.3f} {e.get('jsd', float('nan')):7.4f} "
              f"{e['ttft_ms']:6.0f} {e['net_j']:6.2f} {e['j_per_correct']:7.2f}")

    out = Path(f"results/tables/{args.model}_{args.dataset}_{args.device}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()) + [k for k in ("agree", "jsd") if k not in table[0]])
        writer.writeheader()
        writer.writerows(table)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
