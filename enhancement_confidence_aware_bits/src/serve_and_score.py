"""Start the paper's b5050 llama-server for one model file and score question files with it.

Follows repo/scripts/orin_queue.sh run_one() step by step, for every (model, split):
  sync + drop page cache -> start llama-server (-ngl 99 -c 2048) -> wait for /health
  -> score with the paper's runner (score.py) -> stop server -> pause 10 s.
A file lock (logs/gpu.lock) guarantees only one GPU job at a time.

Usage: serve_and_score.py LABEL MODEL_PATH OUT_DIR SPLIT [SPLIT ...] [--energy] [--limit N]
"""
import argparse
import fcntl
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from caba_config import CFG, P, WORK

SRV = CFG["server"]
LOGS = WORK / "logs"


def healthy(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
        return True
    except Exception:
        return False


def drop_caches():
    subprocess.run(["sync"])
    r = subprocess.run("echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null", shell=True)
    if r.returncode != 0:
        sys.exit("could not drop page cache (passwordless sudo tee needed)")


def run_split(label, model_path, out_dir, split, energy, limit, extra):
    port = SRV["port"]
    if healthy(port):
        sys.exit(f"something is already serving on port {port}; refusing to start")
    drop_caches()
    log = open(LOGS / f"server_{label}_{split}.log", "w")
    cmd = [str(P["infer_bin"] / "llama-server"), "-m", str(model_path), *SRV["args"],
           "--port", str(port), *extra]
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(SRV["health_tries"]):
            if healthy(port) or server.poll() is not None:
                break
            time.sleep(SRV["health_sleep_s"])
        if not healthy(port):
            raise RuntimeError(f"server did not start for {label}, see {log.name}")
        cmd = [str(P["python"]), str(WORK / "src" / "score.py"), label, split, out_dir]
        if energy:
            cmd.append("--energy")
        if limit:
            cmd += ["--limit", str(limit)]
        subprocess.run(cmd, check=True)
    finally:
        server.terminate()
        server.wait()
        log.close()
        time.sleep(SRV["pause_after_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("model_path")
    ap.add_argument("out_dir")
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--energy", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    LOGS.mkdir(exist_ok=True)
    model_path = Path(args.model_path)
    extra = SRV["f16_extra"] if "fp16" in model_path.name or "F16" in args.label else []
    with open(LOGS / "gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)          # waits if another GPU job is running
        for split in args.splits:
            print(f"[{time.strftime('%H:%M:%S')}] === {args.label} {split}"
                  f"{' (energy)' if args.energy else ''}", flush=True)
            run_split(args.label, model_path, args.out_dir, split, args.energy, args.limit, extra)


if __name__ == "__main__":
    main()
