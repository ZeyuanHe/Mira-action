"""Evaluate a joint Mira policy on the bundled RoboTwin random split."""

import argparse
import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path
from .protocol import TASKS, cases, write


def partition(rows, devices, workers):
    slots = devices * workers
    if not slots or len(devices) != len(set(devices)):
        raise ValueError("Use unique device IDs and a positive worker count")
    return [(device, rows[i :: len(slots)]) for i, device in enumerate(slots) if i < len(rows)]


def key(case):
    return f"{case['task']}_{case['seed']}"


def worker(args, device, rows):
    os.environ.update(
        CUDA_VISIBLE_DEVICES=device,
        ROBOTWIN_ROOT=str(args.robotwin_root),
        ROBOTWIN_RENDER_DEVICE="cuda:0",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from .robotwin import rollout, neural

    solver = predictor = None
    if not args.capture_only:
        from .model import Policy

        predictor = Policy(
            args.assets or args.wan.parent,
            args.wan,
            args.tokenizer,
            args.decoder if args.method == "neural" else None,
        )
        if args.method == "solver":
            from .solver import Solver

            solver = Solver()
    execute = rollout.run if args.method == "solver" else neural.run
    for case in rows:
        out = args.output / key(case)
        out.mkdir(exist_ok=False)
        write(out / "case.json", case)
        try:
            report = execute(case, out, args.cycles, predictor, solver)
            print(key(case), report.get("termination"), flush=True)
        except Exception:
            write(out / "failure.json", dict(error=traceback.format_exc()))
            traceback.print_exc()


def summarize(root, rows):
    records = {}
    for c in rows:
        stats = records.setdefault(c["task"], dict(requested=0, completed=0, successes=0, errors=0))
        stats["requested"] += 1
        p = root / key(c) / "report.json"
        r = json.loads(p.read_text()) if p.exists() else {}
        if r.get("completed") and not (p.parent / "failure.json").exists():
            stats["completed"] += 1
            stats["successes"] += int(bool(r.get("success")))
        else:
            stats["errors"] += 1
    records["overall"] = {
        k: sum(x[k] for x in records.values()) for k in next(iter(records.values()))
    }
    for x in records.values():
        x["success_rate"] = x["successes"] / x["completed"] if x["completed"] else None
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=["solver", "neural"], default="solver")
    p.add_argument("--task", choices=["all", *TASKS], default="all")
    p.add_argument("--seed", type=int)
    p.add_argument("--limit", type=int, help="Max total episodes")
    p.add_argument("--cycles", type=int, default=13)
    p.add_argument("--devices", help="Comma-separated GPU IDs, default first visible GPU")
    p.add_argument("--workers-per-gpu", type=int, default=1)
    p.add_argument("--list", action="store_true")
    p.add_argument("--capture-only", action="store_true")
    p.add_argument("--robotwin-root", type=Path, default=os.getenv("ROBOTWIN_ROOT"))
    p.add_argument("--assets", "--foundation", type=Path, help="VAE, text encoder and tokenizer directory")
    for arg in ["tokenizer", "wan", "decoder", "output"]:
        p.add_argument("--" + arg, type=Path)
    a = p.parse_args()
    if min(a.workers_per_gpu, a.cycles) < 1 or a.limit is not None and a.limit < 1:
        p.error("Counts must be positive")
    rows = cases(a.task, a.seed)[: a.limit]
    devices = (a.devices or os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]).split(",")
    if not all(d.isdigit() or d.startswith("GPU-") for d in devices):
        p.error("Invalid GPU IDs")
    jobs = partition(rows, devices, a.workers_per_gpu)
    if a.list:
        for device, subset in jobs:
            print(f"GPU {device} | {len(subset)} scenes")
            for c in subset:
                print(json.dumps(c))
        return
    if not a.output or not a.robotwin_root:
        p.error("Provide --output and --robotwin-root or ROBOTWIN_ROOT")
    if not a.capture_only and (not a.wan or (a.method == "neural" and not a.decoder)):
        p.error("Provide --wan, plus --decoder for neural")
    for k, v in vars(a).items():
        if isinstance(v, Path):
            setattr(a, k, v.resolve(strict=k != "output"))
    a.output.mkdir(parents=True, exist_ok=False)
    write(
        a.output / "run.json",
        dict(
            method=a.method,
            cycles=a.cycles,
            workers=len(jobs),
            capture_only=a.capture_only,
            cases=rows,
        ),
    )
    ctx = mp.get_context("spawn")
    pool = [ctx.Process(target=worker, args=(a, *job)) for job in jobs]
    try:
        for w in pool:
            w.start()
        for w in pool:
            w.join()
    finally:
        for w in pool:
            if w.is_alive():
                w.terminate()
                w.join()
    summary = summarize(a.output, rows)
    if a.capture_only:
        for x in summary.values():
            x["success_rate"] = None
    write(a.output / "summary.json", summary)
    print(summary["overall"])
    if any(w.exitcode for w in pool) or summary["overall"]["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
