"""Shared setup for every CABA script.

- Reads ../config.yaml (JSON syntax) and turns its relative paths into absolute ones.
- Puts ~/tinyml/repo on sys.path so the paper's own code can be imported as ``src.*``
  (this folder's modules are run as plain scripts, so there is no name clash).
- Small helpers for JSONL files and the result-file naming used in this folder.
"""
import json
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent      # .../enhancement_confidence_aware_bits
TINYML = WORK.parent                                # ~/tinyml
CONFIG_FILE = WORK / "config.yaml"


def load_config():
    with CONFIG_FILE.open() as f:
        return json.load(f)


CFG = load_config()
P = {k: (Path(os.path.expanduser(v)) if k == "python" else TINYML / v)
     for k, v in CFG["paths"].items() if not k.startswith("_")}

# make the paper's package importable as `src`
if str(P["repo"]) not in sys.path:
    sys.path.insert(0, str(P["repo"]))

MODELS_DIR = WORK / "models"
PROBS_DIR = WORK / "results" / "probs"
PROBES_DIR = WORK / "results" / "probes"
TABLES_DIR = WORK / "results" / "tables"
FIG_DIR = WORK / "figures"
QUANTIZE_BIN = P["new_llama"] / "build" / "bin" / "llama-quantize"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rows_by_qid(path):
    """Load a probability file as {qid: row}, the format src.common.Table expects."""
    return {r["qid"]: r for r in read_jsonl(path)}


def questions_file(split_tag):
    """'arc' -> data/arc/test.jsonl, 'arc-fit' -> data/arc/fit.jsonl."""
    dataset, _, split = split_tag.partition("-")
    return P["data"] / dataset / f"{split or 'test'}.jsonl"


def result_file(directory, label, split_tag):
    """Result naming in this folder: <label>_<split>_gpu.jsonl, e.g. C1_arc-fit_gpu.jsonl."""
    return Path(directory) / f"{label}_{split_tag}_gpu.jsonl"


def existing_f16_file(split_tag):
    """The paper's Orin F16 output for the 1.5B model, if it exists."""
    path = P["existing_probs"] / f"{CFG['model']}_F16_{split_tag}_gpu.jsonl"
    return path if path.exists() else None


def model_file(label):
    return MODELS_DIR / f"{CFG['model']}-{label}.gguf"
