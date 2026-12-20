# gc-pilot: a pilot comparison of gradient clipping methods

This is the pilot experiment behind slides 8–9 of *When Does Gradient Clipping Help?*
(Optimization for AI, Phase II team project).
It compares **no clipping, norm clipping, value clipping, AGC and AutoClip** under the same training budget,
on two small tasks and with two optimizers.

Everything is plain **NumPy** with hand-written backpropagation (no deep-learning framework), so it runs on a laptop CPU.
The full grid (480 runs) took about 12 minutes on 2 CPU cores.

## Quick start

```bash
pip install -r requirements.txt
python tests/test_pilot.py      # gradient check + clipping unit tests
python run_sweep.py             # 480 runs -> results/runs.csv (resumable)
python smoothness_check.py      # theory check -> results/smoothness_*.csv
python analyze.py               # results/summary.{csv,md}, figures/*.png
```

## Files

| File | What it does |
|---|---|
| `configs/pilot.json` | Every setting: seeds, thresholds, learning-rate grids, task sizes, steps |
| `gcpilot/clipping.py` | The 4 clipping methods + the no-clipping baseline |
| `gcpilot/tasks.py` | Task A (RNN, adding problem) and Task B (MLP, digits), forward and backward passes |
| `gcpilot/optim.py` | SGD with momentum, Adam |
| `gcpilot/train.py` | One run; records divergence, final validation loss/accuracy, clip rate, loss spikes, time per step |
| `run_sweep.py` | Runs the full grid in parallel |
| `analyze.py` | Summary table and learning-rate sensitivity figure |
| `smoothness_check.py` | Correlation between gradient norm and local curvature |
| `tests/test_pilot.py` | Finite-difference gradient check; checks the slide-4 example (3, 1) -> (0.95, 0.32) / (1, 1) |

## Setup

| | |
|---|---|
| Task A | Vanilla tanh RNN (32 hidden units) on the adding problem, sequence length 20, batch 32, 3,000 steps, MSE loss |
| Task B | 4-hidden-layer ReLU MLP (128 units each), **no normalization**, scikit-learn digits (8×8), 1,437 train / 360 validation, batch 64, 1,500 steps |
| Optimizers | SGD + momentum 0.9; Adam (β = 0.9, 0.999) |
| Methods | No clipping · Norm (c = 1) · Value (c = 0.1) · AGC (λ = 0.1, ε = 1e-3, output layer not clipped, as in the paper) · AutoClip (p = 10th percentile) |
| Budget | Every method: the same 8 learning rates (SGD 0.001–3, Adam 0.0001–0.3), 3 seeds, same steps, same data batches per seed |

**Definitions.** A run *diverged* if the loss or gradient became NaN/Inf.
A learning rate *works* for a method if all 3 seeds finished and every final validation loss is below
¼ of the "learned nothing" loss (Task A: MSE of always predicting 1.0 ≈ 0.17; Task B: ln 10 ≈ 2.30).

## Results (from `results/summary.md`)

| Task | Optimizer | Method | Working LRs | Diverged runs | Best val loss (mean ± std) | Best val acc |
|---|---|---|---|---|---|---|
| RNN | SGD | No clipping | 4/8 | 12/24 | 0.0054 ± 0.0010 | – |
| RNN | SGD | Norm | 4/8 | 0/24 | 0.0052 ± 0.0025 | – |
| RNN | SGD | Value | 4/8 | 0/24 | 0.0056 ± 0.0030 | – |
| RNN | SGD | AGC | 4/8 | 10/24 | 0.0086 ± 0.0012 | – |
| RNN | SGD | AutoClip | 2/8 | 0/24 | 0.0066 ± 0.0015 | – |
| MLP | SGD | No clipping | 5/8 | 4/24 | 0.0818 ± 0.0103 | 98.5% |
| MLP | SGD | Norm | 6/8 | 0/24 | 0.0710 ± 0.0239 | 98.4% |
| MLP | SGD | Value | 5/8 | 0/24 | 0.0782 ± 0.0048 | 98.7% |
| MLP | SGD | AGC | 5/8 | 0/24 | 0.0848 ± 0.0194 | 98.5% |
| MLP | SGD | AutoClip | 6/8 | 0/24 | 0.0760 ± 0.0203 | 98.2% |

With Adam, no run diverged for any method, and the number of working learning rates changed by at most one
(full table, including clip rates and time per step, in `results/summary.md`).

Theory check (`smoothness_check.py`, SGD, lr = 0.03, no clipping, seed 0): Spearman ρ between gradient norm and the
local smoothness estimate ‖∇f(x_{t+1}) − ∇f(x_t)‖ / ‖x_{t+1} − x_t‖ (same mini-batch) is **0.89** on the MLP and **0.12** on the RNN.

### Takeaways

1. With SGD, clipping removed the NaN crashes (Norm, Value, AutoClip: 0 diverged runs). AGC still diverged on the RNN.
   In a quick extra check (3 seeds at lr 0.1 and 0.3, not part of the grid), clipping the output layer as well removed those crashes.
2. Not crashing is not the same as learning: at large learning rates the clipped runs stayed finite but did not learn.
   The range of working learning rates grew by at most one grid step, and the best scores were similar.
3. With Adam, clipping mattered much less.
4. The "large gradient ↔ large curvature" relation of Zhang et al. (2020) holds clearly on the MLP but only weakly on the RNN here.

## Limitations

- Small models and tasks; 3 seeds; CPU only. These are pilot numbers, not final results.
- Thresholds (c, λ, p) were fixed in advance, not tuned, so a method can look better or worse because of its threshold.
- Time-per-step ratios come from small NumPy models and do not transfer to GPU training.
- The smoothness check uses one seed and one learning rate.

## Moving to PyTorch for the full study

| Here | PyTorch |
|---|---|
| `NormClip(c)` | `torch.nn.utils.clip_grad_norm_(model.parameters(), c)` |
| `ValueClip(c)` | `torch.nn.utils.clip_grad_value_(model.parameters(), c)` |
| `AGC`, `AutoClip` | ~20 lines each; port from `gcpilot/clipping.py` |

Call the clipping function after `loss.backward()` and before `optimizer.step()`.
