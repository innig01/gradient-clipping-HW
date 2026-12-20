"""Optimizers. Clipping is applied to the gradient *before* the optimizer step."""
import numpy as np


class SGDMomentum:
    """Heavy-ball SGD as in PyTorch: v <- m*v + g ; w <- w - lr*v."""

    def __init__(self, params, lr, momentum=0.9):
        self.lr, self.m = lr, momentum
        self.v = {k: np.zeros_like(p) for k, p in params.items()}

    def step(self, params, grads):
        for k in params:
            self.v[k] = self.m * self.v[k] + grads[k]
            params[k] -= self.lr * self.v[k]


class Adam:
    """Adam [Kingma & Ba, 2015] with bias correction."""

    def __init__(self, params, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = {k: np.zeros_like(p) for k, p in params.items()}
        self.v = {k: np.zeros_like(p) for k, p in params.items()}

    def step(self, params, grads):
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k in params:
            g = grads[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            params[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def make_optimizer(name, params, lr, cfg):
    o = cfg["optimizers"][name]
    if name == "sgd":
        return SGDMomentum(params, lr, momentum=o["momentum"])
    if name == "adam":
        return Adam(params, lr)
    raise ValueError(name)
