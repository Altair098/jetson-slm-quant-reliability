import json
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest

LETTERS = "ABCDEFGH"
PROBS = Path("results/probs")
TABLES = Path("results/tables")
QUANT_ORDER = ["F16", "Q8_0", "Q6_K", "Q5_0", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]
REFERENCE = {"qwen2.5-0.5b": "F16", "qwen2.5-1.5b": "Q8_0"}
EPS = 1e-12


def probs_path(model, quant, dataset, split="test", device="gpu"):
    tag = dataset if split == "test" else f"{dataset}-{split}"
    return PROBS / f"{model}_{quant}_{tag}_{device}.jsonl"


def load(model, quant, dataset, split="test", device="gpu"):
    path = probs_path(model, quant, dataset, split, device)
    if not path.exists():
        return None
    with path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["qid"]: r for r in rows}


class Table:
    def __init__(self, rows, qids=None):
        qids = sorted(rows) if qids is None else list(qids)
        k = max(rows[q]["n_options"] for q in qids)
        self.qids = qids
        self.mask = np.zeros((len(qids), k), dtype=bool)
        p = np.zeros((len(qids), k))
        for i, q in enumerate(qids):
            n = rows[q]["n_options"]
            self.mask[i, :n] = True
            p[i, :n] = np.clip(rows[q]["probs"][:n], EPS, None)
        self.p = p / p.sum(axis=1, keepdims=True)
        self.y = np.array([LETTERS.index(rows[q]["gold"]) for q in qids])
        self.energy = np.array([rows[q].get("energy_j", np.nan) for q in qids])
        self.net_energy = np.array([rows[q].get("net_energy_j", np.nan) for q in qids])
        self.wall_ms = np.array([rows[q].get("wall_ms", np.nan) for q in qids])

    def subset(self, idx):
        out = object.__new__(Table)
        out.qids = [self.qids[i] for i in idx]
        for name in ("mask", "p", "y", "energy", "net_energy", "wall_ms"):
            setattr(out, name, getattr(self, name)[idx])
        return out


def scale(p, mask, t):
    z = np.where(mask, np.log(np.clip(p, EPS, None)) / t, -np.inf)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, None)).mean())


def brier(p, y):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(axis=1).mean())


def ece(p, y, n_bins=15):
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def fit_temperature(p, mask, y):
    res = minimize_scalar(lambda lt: nll(scale(p, mask, np.exp(lt)), y),
                          bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def top2_gap(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def folds(test_qids, fit_qids, k=2):
    if fit_qids:
        return [(sorted(fit_qids), sorted(test_qids), "fit")]
    parts = [[] for _ in range(k)]
    for q in sorted(test_qids):
        parts[zlib.crc32(q.encode()) % k].append(q)
    return [(sorted(q for j, part in enumerate(parts) if j != i for q in part), parts[i], "xfit")
            for i in range(k)]


def mcnemar(a, b):
    n01 = int((~a & b).sum())
    n10 = int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def paired_bootstrap(metric, a, b, y, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = len(y)
    diffs = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        diffs[i] = metric(a[idx], y[idx]) - metric(b[idx], y[idx])
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
