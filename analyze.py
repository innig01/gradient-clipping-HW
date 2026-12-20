"""Summarize results/runs.csv into tables and figures.

A learning rate "works" for a method when all seeds finish without NaN/Inf
AND every seed's final validation loss is below 1/4 of the "learned nothing" loss
(adding problem: MSE of always predicting 1.0; digits: ln 10).

    python analyze.py
Outputs: results/summary.csv, results/summary.md, figures/lr_sensitivity.png
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["none", "norm", "value", "agc", "autoclip"]
LABEL = {"none": "No clipping", "norm": "Norm", "value": "Value", "agc": "AGC", "autoclip": "AutoClip"}
COLOR = {"none": "#4A5260", "norm": "#C8612A", "value": "#2B5F9E", "agc": "#3E8E5A", "autoclip": "#8A5AB5"}
MARKER = {"none": "o", "norm": "s", "value": "^", "agc": "D", "autoclip": "v"}
TASKS = {"rnn_adding": "Task A: RNN, adding problem (MSE)", "mlp_digits": "Task B: MLP, digits (cross-entropy)"}
OPTS = {"sgd": "SGD + momentum", "adam": "Adam"}
WORK_FRACTION = 0.25


def load(path="results/runs.csv"):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k in ["lr", "val_loss", "val_acc", "trivial_loss", "clip_rate", "ms_per_step"]:
            r[k] = float(r[k])
        for k in ["seed", "diverged", "spikes"]:
            r[k] = int(r[k])
    return rows


def per_lr(rows):
    """(task, opt, method, lr) -> stats over seeds."""
    g = defaultdict(list)
    for r in rows:
        g[(r["task"], r["optimizer"], r["method"], r["lr"])].append(r)
    out = {}
    for key, rs in g.items():
        triv = rs[0]["trivial_loss"]
        ok = [r for r in rs if not r["diverged"]]
        losses = np.array([r["val_loss"] for r in ok])
        out[key] = {
            "n": len(rs), "n_div": len(rs) - len(ok),
            "mean_loss": float(np.mean(losses)) if len(ok) == len(rs) else float("nan"),
            "std_loss": float(np.std(losses)) if len(ok) == len(rs) else float("nan"),
            "mean_acc": float(np.mean([r["val_acc"] for r in ok])) if ok and len(ok) == len(rs) else float("nan"),
            "works": len(ok) == len(rs) and bool(np.all(losses < WORK_FRACTION * triv)),
            "clip_rate": float(np.mean([r["clip_rate"] for r in rs])),
            "spikes": float(np.mean([r["spikes"] for r in rs])),
            "ms": float(np.mean([r["ms_per_step"] for r in rs])),
            "trivial": triv,
        }
    return out


def summarize(stats, cfg):
    table = []
    for task in TASKS:
        for opt in OPTS:
            lrs = cfg["optimizers"][opt]["lrs"]
            base_ms = np.mean([stats[(task, opt, "none", lr)]["ms"] for lr in lrs])
            for m in METHODS:
                s = [stats[(task, opt, m, lr)] for lr in lrs]
                working = [lr for lr, x in zip(lrs, s) if x["works"]]
                cand = [(x["mean_loss"], lr, x) for lr, x in zip(lrs, s) if x["n_div"] == 0]
                best_loss, best_lr, bx = min(cand, key=lambda t: t[0]) if cand else (float("nan"), None, None)
                table.append({
                    "task": task, "optimizer": opt, "method": m,
                    "working_lrs": len(working), "of": len(lrs),
                    "working_range": f"{min(working):g}-{max(working):g}" if working else "-",
                    "diverged_runs": sum(x["n_div"] for x in s), "total_runs": sum(x["n"] for x in s),
                    "best_lr": best_lr, "best_val_loss": best_loss,
                    "best_val_loss_std": bx["std_loss"] if bx else float("nan"),
                    "best_val_acc": bx["mean_acc"] if bx else float("nan"),
                    "clip_rate_at_best": bx["clip_rate"] if bx else float("nan"),
                    "loss_spikes_all_runs": float(np.sum([x["spikes"] * x["n"] for x in s])),
                    "time_vs_none": float(np.mean([x["ms"] for x in s]) / base_ms),
                })
    return table


def write_tables(table):
    keys = list(table[0].keys())
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    lines = ["| Task | Optimizer | Method | Working LRs | Diverged runs | Best LR | Best val loss (mean ± std) | Best val acc | Clip rate at best | Time vs none |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in table:
        acc = f"{100 * t['best_val_acc']:.1f}%" if np.isfinite(t["best_val_acc"]) else "-"
        lines.append(f"| {t['task']} | {t['optimizer']} | {LABEL[t['method']]} | {t['working_lrs']}/{t['of']} ({t['working_range']}) | "
                     f"{t['diverged_runs']}/{t['total_runs']} | {t['best_lr']:g} | {t['best_val_loss']:.4f} ± {t['best_val_loss_std']:.4f} | {acc} | "
                     f"{100 * t['clip_rate_at_best']:.0f}% | {t['time_vs_none']:.2f}x |")
    open("results/summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(stats, cfg):
    os.makedirs("figures", exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for i, task in enumerate(TASKS):
        for j, opt in enumerate(OPTS):
            ax = axes[i, j]
            lrs = cfg["optimizers"][opt]["lrs"]
            triv = stats[(task, opt, "none", lrs[0])]["trivial"]
            top = triv * 4
            for k, m in enumerate(METHODS):
                ys = [stats[(task, opt, m, lr)]["mean_loss"] for lr in lrs]
                ax.plot(lrs, ys, color=COLOR[m], marker=MARKER[m], lw=2, ms=6,
                        ls="--" if m == "none" else "-", label=LABEL[m])
                div = [lr for lr in lrs if stats[(task, opt, m, lr)]["n_div"] > 0]
                # one row of x marks per method, so marks of different methods do not hide each other
                ax.scatter(div, [top * 1.35 * 0.8 ** k] * len(div), color=COLOR[m], marker="x", s=60, zorder=5)
            ax.axhline(triv, color="#9AA0A6", lw=1, ls=":")
            ax.axhline(WORK_FRACTION * triv, color="#9AA0A6", lw=1, ls="-.")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(top=top * 1.8)
            ax.set_title(f"{TASKS[task]} - {OPTS[opt]}", fontsize=11)
            ax.set_xlabel("learning rate")
            ax.set_ylabel("final validation loss (mean of 3 seeds)")
            ax.grid(True, which="major", color="#E5E7EB", lw=0.8)
    axes[0, 0].legend(loc="lower right", fontsize=9, frameon=False)
    fig.suptitle("Learning-rate sensitivity. x at top = at least one seed diverged (NaN). "
                 "Dotted: 'learned nothing' loss; dash-dot: 'works' threshold (1/4 of it).", fontsize=10)
    fig.savefig("figures/lr_sensitivity.png", dpi=160)


def plot_smoothness():
    path = "results/smoothness_summary.json"
    if not os.path.exists(path):
        return
    summ = json.load(open(path))
    fig, axes = plt.subplots(1, len(summ), figsize=(10, 4), constrained_layout=True)
    for ax, (task, s) in zip(np.atleast_1d(axes), summ.items()):
        d = np.genfromtxt(f"results/smoothness_{task}.csv", delimiter=",", names=True)
        ax.scatter(d["grad_norm"], d["local_smoothness"], s=6, alpha=0.35, color="#2B5F9E", edgecolors="none")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("gradient norm ||g||")
        ax.set_ylabel("local smoothness estimate")
        ax.set_title(f"{TASKS[task].split('(')[0].strip()} - Spearman rho = {s['spearman_rho']:.2f}", fontsize=10)
        ax.grid(True, color="#E5E7EB", lw=0.8)
    fig.savefig("figures/smoothness.png", dpi=160)


def main():
    cfg = json.load(open("configs/pilot.json"))
    stats = per_lr(load())
    table = summarize(stats, cfg)
    write_tables(table)
    plot(stats, cfg)
    plot_smoothness()


if __name__ == "__main__":
    main()
