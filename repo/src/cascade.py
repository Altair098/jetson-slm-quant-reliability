import argparse

import numpy as np
import pandas as pd

from src.common import TABLES, Table, fit_temperature, folds, load, mcnemar, scale, top2_gap


def pick_threshold(score, small_ok, large_ok, max_drop):
    target = large_ok.mean() - max_drop
    for tau in np.concatenate(([-np.inf], np.sort(score))):
        up = score <= tau
        if np.where(up, large_ok, small_ok).mean() >= target:
            return float(tau)
    return float(np.inf)


def run(args):
    s_test = load(args.small, args.small_quant, args.dataset)
    l_test = load(args.large, args.large_quant, args.dataset)
    if s_test is None or l_test is None:
        raise SystemExit("missing test results for the small or large model")
    qids = sorted(set(s_test) & set(l_test))
    s_fit = load(args.small, args.small_quant, args.dataset, "fit") or {}
    l_fit = load(args.large, args.large_quant, args.dataset, "fit") or {}
    fit_q = sorted(set(s_fit) & set(l_fit))

    parts = []
    for f_q, e_q, protocol in folds(qids, fit_q):
        s_src, l_src = (s_fit, l_fit) if protocol == "fit" else (s_test, l_test)
        sf, lf = Table(s_src, f_q), Table(l_src, f_q)
        se, le = Table(s_test, e_q), Table(l_test, e_q)
        t = fit_temperature(sf.p, sf.mask, sf.y)
        score_f = top2_gap(scale(sf.p, sf.mask, t))
        tau = pick_threshold(score_f, sf.p.argmax(1) == sf.y, lf.p.argmax(1) == lf.y, args.max_drop)
        parts.append((se, le, top2_gap(scale(se.p, se.mask, t)), tau, t, protocol))

    small_ok = np.concatenate([se.p.argmax(1) == se.y for se, *_ in parts])
    large_ok = np.concatenate([le.p.argmax(1) == le.y for _, le, *_ in parts])
    score = np.concatenate([p[2] for p in parts])
    up = np.concatenate([p[2] <= p[3] for p in parts])
    cost = {}
    for key in ("energy", "net_energy", "wall_ms"):
        cost[key] = (np.concatenate([getattr(se, key) for se, *_ in parts]),
                     np.concatenate([getattr(le, key) for _, le, *_ in parts]))
    return parts, small_ok, large_ok, score, up, cost


def summarize(name, ok, up, cost):
    e = cost["energy"][0] + up * cost["energy"][1]
    ne = cost["net_energy"][0] + up * cost["net_energy"][1]
    ms = cost["wall_ms"][0] + up * cost["wall_ms"][1]
    return {"policy": name, "acc": ok.mean(), "escalated": up.mean(), "J_per_q": e.mean(),
            "net_J_per_q": ne.mean(), "J_per_correct": e.sum() / max(ok.sum(), 1),
            "ms_mean": ms.mean(), "ms_p95": np.percentile(ms, 95)}


def curve(score, small_ok, large_ok, cost):
    n = len(score)
    order = np.argsort(score, kind="stable")
    benefit = np.select([large_ok & ~small_ok, small_ok & ~large_ok], [0, 2], default=1)
    oracle_order = np.argsort(benefit, kind="stable")
    rows = []
    for rate in np.linspace(0, 1, 21):
        k = int(round(rate * n))
        for name, idx in (("confidence", order), ("oracle", oracle_order)):
            up = np.zeros(n, dtype=bool)
            up[idx[:k]] = True
            ok = np.where(up, large_ok, small_ok)
            rows.append({"policy": name, **summarize(name, ok, up, cost), "rate": rate})
        rows.append({"policy": "random", "rate": rate, "escalated": rate,
                     "acc": (1 - rate) * small_ok.mean() + rate * large_ok.mean(),
                     "J_per_q": cost["energy"][0].mean() + rate * cost["energy"][1].mean(),
                     "net_J_per_q": cost["net_energy"][0].mean()
                     + rate * cost["net_energy"][1].mean(),
                     "ms_mean": cost["wall_ms"][0].mean() + rate * cost["wall_ms"][1].mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", default="qwen2.5-0.5b")
    ap.add_argument("--small-quant", default="Q8_0")
    ap.add_argument("--large", default="qwen2.5-1.5b")
    ap.add_argument("--large-quant", default="Q4_K_M")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-drop", type=float, default=0.01)
    args = ap.parse_args()

    parts, small_ok, large_ok, score, up, cost = run(args)
    n = len(small_ok)
    none, every = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
    cascade_ok = np.where(up, large_ok, small_ok)
    table = pd.DataFrame([
        summarize("always-small", small_ok, none, cost),
        summarize("always-large", large_ok, every, {k: (np.zeros(n), v[1]) for k, v in cost.items()}),
        summarize("cascade", cascade_ok, up, cost),
    ])
    large_j = table.loc[1, "J_per_q"]
    table["saving_vs_large"] = 1 - table["J_per_q"] / large_j

    tag = f"{args.small}-{args.small_quant}_{args.large}-{args.large_quant}_{args.dataset}"
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"e3_{tag}.csv", index=False, float_format="%.4f")
    curve(score, small_ok, large_ok, cost).to_csv(TABLES / f"e3_{tag}_curve.csv", index=False,
                                                  float_format="%.4f")

    pd.set_option("display.width", 200)
    taus = ", ".join(f"{p[3]:.3f}" for p in parts)
    temps = ", ".join(f"{p[4]:.2f}" for p in parts)
    print(f"{tag}  n={n}  protocol={parts[0][5]}  T={temps}  tau={taus}  max_drop={args.max_drop}\n")
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"\nMcNemar cascade vs always-large: p = {mcnemar(cascade_ok, large_ok):.3f}")
    print(f"saved {TABLES / f'e3_{tag}.csv'} and the _curve.csv")


if __name__ == "__main__":
    main()
