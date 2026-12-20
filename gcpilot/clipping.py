"""Gradient clipping methods.

Every clipper is called as ``new_grads, fired = clipper(grads, params)``.
``grads`` and ``params`` are dicts of NumPy arrays with the same keys.
Weight matrices are stored as (fan_in, fan_out), so one *unit* is one column.
"""
import numpy as np


def global_norm(grads):
    """L2 norm of all gradients joined into one vector: ||g||."""
    return float(np.sqrt(sum(np.sum(g * g) for g in grads.values())))


class NoClip:
    """Baseline: use the gradient as it is."""
    name = "none"

    def __call__(self, grads, params):
        return grads, False


class NormClip:
    """Norm clipping [Pascanu et al., 2013]: g <- g * min(1, c / ||g||)."""
    name = "norm"

    def __init__(self, c=1.0):
        self.c = c

    def __call__(self, grads, params):
        n = global_norm(grads)
        if n > self.c:
            scale = self.c / (n + 1e-12)
            return {k: g * scale for k, g in grads.items()}, True
        return grads, False


class ValueClip:
    """Value clipping [Mikolov, 2012]: each component g_i <- clamp(g_i, -c, c)."""
    name = "value"

    def __init__(self, c=0.1):
        self.c = c

    def __call__(self, grads, params):
        fired = any(bool(np.any(np.abs(g) > self.c)) for g in grads.values())
        return {k: np.clip(g, -self.c, self.c) for k, g in grads.items()}, fired


def unitwise_norm(x):
    """Norm per output unit (one column of a (fan_in, fan_out) matrix).
    Vectors such as biases are treated as one unit, as in the NFNet code."""
    if x.ndim <= 1:
        return np.sqrt(np.sum(x * x))
    return np.sqrt(np.sum(x * x, axis=0, keepdims=True))


class AGC:
    """Adaptive gradient clipping [Brock et al., 2021].

    For every unit i: if ||G_i|| / max(||W_i||, eps) > lam, rescale G_i so the
    ratio becomes lam. As recommended in the paper, the output layer is not clipped.
    """
    name = "agc"

    def __init__(self, lam=0.1, eps=1e-3, skip=()):
        self.lam, self.eps, self.skip = lam, eps, set(skip)

    def __call__(self, grads, params):
        out, fired = {}, False
        for k, g in grads.items():
            if k in self.skip:
                out[k] = g
                continue
            max_norm = self.lam * np.maximum(unitwise_norm(params[k]), self.eps)
            g_norm = unitwise_norm(g)
            trigger = g_norm > max_norm
            scale = np.where(trigger, max_norm / np.maximum(g_norm, 1e-6), 1.0)
            out[k] = g * scale
            fired = fired or bool(np.any(trigger))
        return out, fired


class AutoClip:
    """AutoClip [Seetharaman et al., 2020]: norm clipping with
    c = p-th percentile of every gradient norm seen so far in training."""
    name = "autoclip"

    def __init__(self, p=10.0):
        self.p = p
        self.history = []

    def __call__(self, grads, params):
        n = global_norm(grads)
        self.history.append(n)
        c = float(np.percentile(self.history, self.p))
        if n > c:
            scale = c / (n + 1e-12)
            return {k: g * scale for k, g in grads.items()}, True
        return grads, False


def make_clipper(name, cfg, output_layer=()):
    """Build a clipper from the config's "methods" block."""
    m = cfg["methods"][name]
    if name == "none":
        return NoClip()
    if name == "norm":
        return NormClip(c=m["c"])
    if name == "value":
        return ValueClip(c=m["c"])
    if name == "agc":
        return AGC(lam=m["lam"], eps=m["eps"], skip=output_layer)
    if name == "autoclip":
        return AutoClip(p=m["p"])
    raise ValueError(name)
