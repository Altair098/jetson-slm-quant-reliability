"""Build model files with the NEW llama-quantize and record them in models/MANIFEST.csv.

Every compared file is made by the same quantizer binary on the same machine from the
same F16 file (the paper showed that quantizing elsewhere changes Q2_K accuracy).

Labels:
  B1..B6          baselines from config.yaml["baselines"]
  P00..P13        probes: B1 (plain Q2_K) with all tensors of block group g set to q4_k
  J1, C1, C1i ... allocated models; their groups come from results/tables/allocation.json

Usage: quantize.py LABEL [LABEL ...]
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time

from caba_config import CFG, MODELS_DIR, P, QUANTIZE_BIN, TABLES_DIR, WORK, model_file

PRE = CFG["preregistration"]
MANIFEST = MODELS_DIR / "MANIFEST.csv"
FIELDS = ["label", "ftype", "imatrix", "q4k_groups", "q4k_blocks", "bytes", "mb", "sha256",
          "quantizer_commit", "created"]
MIN_FREE_BYTES = 3 * 10**9          # never let free disk drop below 3 GB


def group_blocks(group):
    size = PRE["group_size"]
    return list(range(group * size, group * size + size))


def block_pattern(groups):
    blocks = sorted(b for g in groups for b in group_blocks(g))
    return "^blk\\.(" + "|".join(map(str, blocks)) + ")\\.=" + PRE["probe_type"], blocks


ALLOW_ALLOCATED = WORK / "logs" / "ALLOW_ALLOCATED"   # J/C models are built only if present


def spec(label):
    """Return (ftype, use_imatrix, groups_upgraded_to_q4k) for a label."""
    base = CFG["baselines"][PRE["probe_base"]]
    if label in CFG["baselines"]:
        b = CFG["baselines"][label]
        return b["ftype"], b["imatrix"], []
    if label.startswith("P") and label[1:].isdigit():
        return base["ftype"], base["imatrix"], [int(label[1:])]
    if label == "B1R":       # check: B1 rebuilt through the probe code path, no override
        return base["ftype"], base["imatrix"], []
    if label == "PALL":      # check: all 14 groups raised to q4_k on top of B1
        n_groups = CFG["n_blocks"] // PRE["group_size"]
        return base["ftype"], base["imatrix"], list(range(n_groups))
    if label in CFG["allocated"]:
        if not ALLOW_ALLOCATED.exists():
            sys.exit(f"{label}: building allocated models is on hold "
                     f"(create {ALLOW_ALLOCATED.name} to allow)")
        a = CFG["allocated"][label]
        # pre-registered allocations, or the post-hoc positive-only ones (amendment A1)
        name = "allocation_amended.json" if a.get("source") == "amended" else "allocation.json"
        alloc = json.loads((TABLES_DIR / name).read_text())
        groups = alloc[a["score"]][a["budget"]]["groups"]
        return CFG["baselines"][PRE["probe_base"]]["ftype"], a["imatrix"], groups
    sys.exit(f"unknown label {label}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def quantizer_commit():
    r = subprocess.run(["git", "-C", str(P["new_llama"]), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip()


def update_manifest(row):
    rows = []
    if MANIFEST.exists():
        with MANIFEST.open() as f:
            rows = [r for r in csv.DictReader(f) if r["label"] != row["label"]]
    rows.append(row)
    with MANIFEST.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def build(label):
    ftype, use_imatrix, groups = spec(label)
    out = model_file(label)
    if out.exists():
        print(f"{label}: {out.name} already exists, skipping")
        return out
    free = shutil.disk_usage(WORK).free
    if free - 1.5e9 < MIN_FREE_BYTES:        # a 1.5B low-bit file is < 1.5 GB
        sys.exit(f"STOP: only {free / 1e9:.1f} GB free; building {label} could go below 3 GB")

    cmd = [str(QUANTIZE_BIN)]
    if use_imatrix:
        cmd += ["--imatrix", str(P["imatrix_rand"])]
    blocks = []
    if groups:
        pattern, blocks = block_pattern(groups)
        cmd += ["--tensor-type", pattern]
    tmp = out.with_suffix(".gguf.part")
    cmd += [str(P["f16_model"]), str(tmp), ftype, str(CFG["quantize_threads"])]
    log = WORK / "logs" / f"quantize_{label}.log"
    t0 = time.time()
    with log.open("w") as f:
        f.write(" ".join(cmd) + "\n\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        sys.exit(f"quantize failed for {label}, see {log}")
    tmp.rename(out)
    size = out.stat().st_size
    row = {"label": label, "ftype": ftype, "imatrix": "rand" if use_imatrix else "none",
           "q4k_groups": " ".join(map(str, groups)), "q4k_blocks": " ".join(map(str, blocks)),
           "bytes": size, "mb": f"{size / 1e6:.3f}", "sha256": sha256(out),
           "quantizer_commit": quantizer_commit(),
           "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    update_manifest(row)
    print(f"{label}: {ftype} imatrix={row['imatrix']} groups=[{row['q4k_groups']}] "
          f"{row['mb']} MB sha256={row['sha256'][:12]} ({time.time() - t0:.0f} s)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    args = ap.parse_args()
    MODELS_DIR.mkdir(exist_ok=True)
    for label in args.labels:
        build(label)


if __name__ == "__main__":
    main()
