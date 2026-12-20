"""Run the full grid: task x optimizer x method x learning rate x seed.

Every method gets the same learning-rate grid, the same number of steps and the
same seeds (same data batches), so the tuning budget is equal.
Results are appended to results/runs.csv; finished runs are skipped on restart.

    python run_sweep.py                    # everything
    python run_sweep.py --task rnn_adding  # one task
    python run_sweep.py --workers 4
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

from gcpilot.train import run_one

FIELDS = ["task", "optimizer", "method", "lr", "seed", "diverged", "div_step", "val_loss", "val_acc",
          "trivial_loss", "clip_rate", "spikes", "ms_per_step"]


def _job(args):
    return run_one(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.json")
    ap.add_argument("--task", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/runs.csv")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for r in csv.DictReader(f):
                done.add((r["task"], r["optimizer"], r["method"], float(r["lr"]), int(r["seed"])))

    jobs = []
    for task in cfg["tasks"]:
        if a.task and task != a.task:
            continue
        for opt, o in cfg["optimizers"].items():
            for method in cfg["methods"]:
                for lr in o["lrs"]:
                    for seed in cfg["seeds"]:
                        if (task, opt, method, float(lr), seed) not in done:
                            jobs.append((task, opt, method, lr, seed, cfg))
    print(f"{len(jobs)} runs to do ({len(done)} already done)")

    new_file = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, Pool(a.workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i, r in enumerate(pool.imap_unordered(_job, jobs), 1):
            w.writerow(r)
            f.flush()
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")


if __name__ == "__main__":
    main()
