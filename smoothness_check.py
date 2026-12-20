"""Theory check [Zhang et al., 2020]: is local curvature larger when the gradient is larger?

Train without clipping (SGD + momentum) and, at every step t, estimate the local smoothness
on the same mini-batch B_t:

    L_t = || grad f(x_{t+1}; B_t) - grad f(x_t; B_t) || / || x_{t+1} - x_t ||

Then report the Spearman rank correlation between ||grad f(x_t)|| and L_t.

    python smoothness_check.py
"""
import csv
import json
import os

import numpy as np

from gcpilot.clipping import global_norm
from gcpilot.optim import make_optimizer
from gcpilot.tasks import make_task


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def trace(task_name, lr, seed, cfg):
    task = make_task(task_name, cfg)
    params = task.init_params(np.random.default_rng(seed))
    opt = make_optimizer("sgd", params, lr, cfg)
    data_rng = np.random.default_rng(1000 + seed)
    rows = []
    for step in range(cfg["tasks"][task_name]["steps"]):
        xb, yb = task.train_batch(data_rng)
        _, g = task.loss_and_grads(params, xb, yb)
        old = {k: v.copy() for k, v in params.items()}
        opt.step(params, g)
        _, g2 = task.loss_and_grads(params, xb, yb)          # same batch, new point
        dx = np.sqrt(sum(np.sum((params[k] - old[k]) ** 2) for k in params))
        dg = np.sqrt(sum(np.sum((g2[k] - g[k]) ** 2) for k in params))
        if dx > 0:
            rows.append((step, global_norm(g), dg / dx))
    return rows


def main():
    cfg = json.load(open("configs/pilot.json"))
    os.makedirs("results", exist_ok=True)
    settings = cfg.get("smoothness_check", {"rnn_adding": 0.03, "mlp_digits": 0.03})
    out = {}
    for task_name, lr in settings.items():
        rows = trace(task_name, lr, seed=0, cfg=cfg)
        with open(f"results/smoothness_{task_name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "grad_norm", "local_smoothness"])
            w.writerows(rows)
        gn = np.array([r[1] for r in rows])
        ls = np.array([r[2] for r in rows])
        rho = spearman(gn, ls)
        out[task_name] = {"lr": lr, "steps": len(rows), "spearman_rho": rho}
        print(f"{task_name} (SGD, lr={lr}): Spearman rho(grad norm, local smoothness) = {rho:.2f} over {len(rows)} steps")
    json.dump(out, open("results/smoothness_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
