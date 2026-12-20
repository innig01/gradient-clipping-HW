"""One training run = one (task, optimizer, clipping method, learning rate, seed)."""
import time
import numpy as np

from .clipping import global_norm, make_clipper
from .optim import make_optimizer
from .tasks import make_task


def run_one(task_name, opt_name, method, lr, seed, cfg):
    task = make_task(task_name, cfg)
    steps = cfg["tasks"][task_name]["steps"]
    rng = np.random.default_rng(seed)
    params = task.init_params(rng)
    opt = make_optimizer(opt_name, params, lr, cfg)
    clipper = make_clipper(method, cfg, output_layer=task.output_layer)
    data_rng = np.random.default_rng(1000 + seed)   # same batches for every method with this seed

    diverged, div_step, fired, spikes, done = False, -1, 0, 0, 0
    losses = []
    t0 = time.perf_counter()
    with np.errstate(all="ignore"):
        for step in range(steps):
            xb, yb = task.train_batch(data_rng)
            loss, grads = task.loss_and_grads(params, xb, yb)
            if not np.isfinite(loss) or not np.isfinite(global_norm(grads)):
                diverged, div_step = True, step
                break
            # a "spike": loss above 3x the median of the previous 50 steps
            # and above half of the "learned nothing" loss (ignores tiny wiggles near zero)
            if step >= 50 and loss > max(3.0 * np.median(losses[-50:]), 0.5 * task.trivial_loss):
                spikes += 1
            losses.append(loss)
            grads, f = clipper(grads, params)
            fired += int(f)
            opt.step(params, grads)
            done += 1
        elapsed = time.perf_counter() - t0
        ev = task.evaluate(params) if not diverged else {}

    val_loss = ev.get("val_loss", float("nan"))
    if not np.isfinite(val_loss):
        diverged, val_loss = True, float("nan")
    return {
        "task": task_name, "optimizer": opt_name, "method": method, "lr": lr, "seed": seed,
        "diverged": int(diverged), "div_step": div_step,
        "val_loss": val_loss, "val_acc": ev.get("val_acc", float("nan")) if not diverged else float("nan"),
        "trivial_loss": task.trivial_loss,
        "clip_rate": fired / max(done, 1), "spikes": spikes,
        "ms_per_step": 1000.0 * elapsed / max(done, 1),
    }
