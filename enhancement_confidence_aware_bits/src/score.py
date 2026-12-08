"""Score one question file against a running llama-server, with the paper's own runner.

This is a thin wrapper around ``repo/src/run.py`` (imported, not copied):
- it changes the working directory to this folder first, because run.py writes its
  power trace and run record to the relative folders results/power and results/runs;
- it passes --out so the probabilities land in this folder, not in repo/results.
Everything else (prompt, letter scoring, power sampling, idle baseline, resume) is the
paper's code unchanged.

Usage: score.py LABEL SPLIT_TAG OUT_DIR [--energy] [--limit N]
  e.g. score.py C1 arc results/probs --energy
"""
import argparse
import os
import sys

from caba_config import CFG, WORK, questions_file, result_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("split_tag")
    ap.add_argument("out_dir")
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--port", type=int, default=CFG["server"]["port"])
    args = ap.parse_args()

    os.chdir(WORK)
    out = result_file(WORK / args.out_dir, args.label, args.split_tag)
    out.parent.mkdir(parents=True, exist_ok=True)

    from src import run as paper_run  # the paper's runner

    argv = ["run.py", "--questions", str(questions_file(args.split_tag)),
            "--model", CFG["model"], "--quant", args.label, "--family", CFG["family"],
            "--device", "gpu", "--url", f"http://127.0.0.1:{args.port}", "--out", str(out)]
    if args.energy:
        argv.append("--energy")
    if args.limit:
        argv += ["--limit", str(args.limit)]
    sys.argv = argv
    paper_run.main()


if __name__ == "__main__":
    main()
