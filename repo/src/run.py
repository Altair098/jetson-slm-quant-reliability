import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from src.client import LlamaServerClient
from src.prompt import build_prompt


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def finished_qids(path):
    if not path.exists():
        return set()
    return {row["qid"] for row in load_jsonl(path)}


def measure_idle(sampler, warmup_s, idle_s):
    time.sleep(warmup_s)
    t0 = time.monotonic()
    time.sleep(idle_s)
    return sampler.mean_watts(t0, time.monotonic())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--quant", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--device", required=True, choices=["gpu", "cpu"])
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--energy", action="store_true")
    parser.add_argument("--warmup-s", type=float, default=5.0)
    parser.add_argument("--idle-s", type=float, default=10.0)
    args = parser.parse_args()

    questions = load_jsonl(args.questions)[: args.limit]
    dataset = questions[0]["dataset"]
    if questions[0]["split"] != "test":
        dataset = f"{dataset}-{questions[0]['split']}"
    out = Path(args.out or f"results/probs/{args.model}_{args.quant}_{dataset}_{args.device}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = finished_qids(out)
    client = LlamaServerClient(url=args.url)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    started_at = datetime.now().isoformat(timespec="seconds")

    sampler, idle = None, None
    if args.energy:
        from src.power import PowerSampler  # only needs a power monitor when --energy is set
        sampler = PowerSampler()
        sampler.start()
        idle = measure_idle(sampler, args.warmup_s, args.idle_s)
        print(f"idle W (in, gpu, cpu): {[round(w, 3) for w in idle]}", flush=True)

    start = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["qid"] in skip:
                continue
            prompt = build_prompt(args.family, q["question"], q["options"], q.get("context"))
            t0 = time.monotonic()
            result = client.score(prompt, len(q["options"]))
            t1 = time.monotonic()
            row = {
                "qid": q["qid"],
                "dataset": q["dataset"],
                "split": q["split"],
                "gold": q["gold"],
                "n_options": len(q["options"]),
                "model": args.model,
                "quant": args.quant,
                "device": args.device,
                **result,
                "wall_ms": (t1 - t0) * 1000,
                "correct": result["pred"] == q["gold"],
            }
            watts = sampler.mean_watts(t0, t1) if sampler else None
            if watts:
                seconds = t1 - t0
                row.update({
                    "power_in_w": watts[0],
                    "power_gpu_w": watts[1],
                    "power_cpu_w": watts[2],
                    "idle_in_w": idle[0],
                    "energy_j": watts[0] * seconds,
                    "net_energy_j": (watts[0] - idle[0]) * seconds,
                })
            f.write(json.dumps(row) + "\n")
            f.flush()
            energy_text = f" net={row['net_energy_j']:.2f}J" if "net_energy_j" in row else ""
            print(
                f"[{i}/{len(questions)}] {q['qid']} pred={result['pred']} gold={q['gold']} "
                f"conf={max(result['probs']):.3f} ttft={result['ttft_ms']:.0f}ms{energy_text}",
                flush=True,
            )

    if sampler:
        sampler.stop()
        power_dir = Path("results/power")
        power_dir.mkdir(parents=True, exist_ok=True)
        sampler.save(power_dir / f"{out.stem}_{stamp}.csv")

    runs_dir = Path("results/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / f"{out.stem}_{stamp}.json", "w") as f:
        json.dump({
            "args": vars(args),
            "idle_w": idle,
            "started_at": started_at,
            "ended_at": datetime.now().isoformat(timespec="seconds"),
        }, f, indent=2)

    rows = load_jsonl(out)
    accuracy = sum(r["correct"] for r in rows) / len(rows)
    mean_ttft = sum(r["ttft_ms"] for r in rows) / len(rows)
    incomplete = sum(r["letters_found"] < r["n_options"] for r in rows)
    print(f"\n{out}")
    print(f"questions: {len(rows)}  accuracy: {accuracy:.3f}  mean ttft: {mean_ttft:.0f} ms  "
          f"missing letters: {incomplete}  wall time: {time.time() - start:.1f} s")
    energies = [r["net_energy_j"] for r in rows if "net_energy_j" in r]
    if energies:
        print(f"mean net energy: {sum(energies) / len(energies):.3f} J/question  ({len(energies)} questions)")


if __name__ == "__main__":
    main()
