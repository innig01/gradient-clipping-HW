"""Sanity tests. Run:  python tests/test_pilot.py"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gcpilot.clipping import AGC, AutoClip, NormClip, ValueClip  # noqa: E402
from gcpilot.tasks import AddingRNN, DigitsMLP  # noqa: E402


def grad_check(task, seed=0, n_checks=40, h=1e-6):
    """Compare hand-written gradients with central finite differences."""
    rng = np.random.default_rng(seed)
    p = task.init_params(rng)
    x, y = task.train_batch(rng)
    _, g = task.loss_and_grads(p, x, y)
    worst = 0.0
    for _ in range(n_checks):
        k = list(p)[rng.integers(len(p))]
        i = tuple(rng.integers(s) for s in p[k].shape)
        old = p[k][i]
        p[k][i] = old + h
        lp, _ = task.loss_and_grads(p, x, y, need_grad=False)
        p[k][i] = old - h
        lm, _ = task.loss_and_grads(p, x, y, need_grad=False)
        p[k][i] = old
        num = (lp - lm) / (2 * h)
        rel = abs(num - g[k][i]) / max(1e-8, abs(num) + abs(g[k][i]))
        worst = max(worst, rel)
    return worst


def test_gradients():
    cfg = json.load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "pilot.json")))
    for task in (AddingRNN(**cfg["tasks"]["rnn_adding"]), DigitsMLP(**cfg["tasks"]["mlp_digits"])):
        err = grad_check(task)
        print(f"{task.name}: worst relative gradient error = {err:.2e}")
        assert err < 1e-4, task.name


def test_clipping_2d_example():
    """The 2D example on the slides: g = (3, 1), c = 1."""
    g = {"w": np.array([3.0, 1.0])}
    p = {"w": np.array([0.0, 0.0])}
    gn, fired = NormClip(1.0)(g, p)
    assert fired and np.allclose(gn["w"], [0.9487, 0.3162], atol=1e-4)
    gv, fired = ValueClip(1.0)(g, p)
    assert fired and np.allclose(gv["w"], [1.0, 1.0])
    ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))
    print(f"norm clip -> {np.round(gn['w'], 2)} ({ang(gn['w']):.1f} deg), "
          f"value clip -> {gv['w']} ({ang(gv['w']):.1f} deg)")
    gs, fired = NormClip(10.0)(g, p)          # small gradient: unchanged
    assert not fired and np.allclose(gs["w"], g["w"])


def test_agc_and_autoclip():
    W = np.ones((4, 2))                      # each column (unit) has norm 2
    G = np.array([[1.0, 0.01]] * 4)          # unit 0 norm 2 (ratio 1), unit 1 norm 0.02 (ratio 0.01)
    out, fired = AGC(lam=0.1)({"W": G}, {"W": W})
    assert fired
    assert np.isclose(np.linalg.norm(out["W"][:, 0]), 0.2)   # clipped to lam * ||W_0|| = 0.2
    assert np.allclose(out["W"][:, 1], G[:, 1])               # under the limit: unchanged
    ac = AutoClip(p=10)
    for n in [1.0, 2.0, 3.0, 4.0, 5.0]:
        out, _ = ac({"w": np.array([n])}, {})
    assert np.isclose(out["w"][0], np.percentile([1, 2, 3, 4, 5], 10))
    print("AGC and AutoClip behave as specified")


if __name__ == "__main__":
    test_gradients()
    test_clipping_2d_example()
    test_agc_and_autoclip()
    print("all tests passed")
