import argparse
import json
import random
from pathlib import Path

import numpy as np

from src.common import Table, load, top2_gap
from src.prompt import build_prompt


def render(item):
    gold = item.get("gold", item.get("answer"))
    prompt = build_prompt("qwen2.5", item["question"], item["options"], item.get("context"))
    return f"{prompt}{gold}<|im_end|>\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-1.5b")
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--n", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="calib")
    args = ap.parse_args()

    with open("data/arc/qcal.jsonl") as f:
        questions = {q["qid"]: q for q in map(json.loads, f)}
    rows = load(args.model, args.quant, "arc", "qcal")
    if rows is None:
        raise SystemExit("missing qcal results")
    table = Table(rows)
    gap = top2_gap(table.p)
    correct = table.p.argmax(axis=1) == table.y
    index = {q: i for i, q in enumerate(table.qids)}

    sets = {
        "doubt": [table.qids[i] for i in np.argsort(gap, kind="stable")[:args.n]],
        "rand": random.Random(args.seed).sample(sorted(index), args.n),
    }
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    summary = {"source": f"{args.model}_{args.quant}_arc-qcal", "n": args.n, "seed": args.seed}
    for name, qids in sets.items():
        text = "".join(render(questions[q]) for q in qids)
        (out / f"arc_{name}.txt").write_text(text)
        idx = [index[q] for q in qids]
        summary[name] = {"mean_gap": float(gap[idx].mean()), "acc": float(correct[idx].mean()),
                         "chars": len(text), "qids": qids}
        print(f"{name:6s} n={len(qids)} mean_gap={gap[idx].mean():.3f} "
              f"acc={correct[idx].mean():.3f} chars={len(text)}")
    overlap = len(set(sets["doubt"]) & set(sets["rand"]))
    summary["overlap"] = overlap
    (out / "selection.json").write_text(json.dumps(summary, indent=1))
    print(f"overlap between sets: {overlap}")


if __name__ == "__main__":
    main()
