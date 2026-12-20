"""Two small tasks with hand-written forward and backward passes (NumPy only).

Task A  rnn_adding : vanilla tanh RNN on the adding problem
                     [Hochreiter & Schmidhuber, 1997; Pascanu et al., 2013].
Task B  mlp_digits : 4-hidden-layer ReLU MLP with no normalization layers,
                     on the scikit-learn digits data (8x8 images, 10 classes).

Weight matrices are (fan_in, fan_out).
"""
import numpy as np


def orthogonal(n, rng):
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    return q * np.sign(np.diag(r))


class AddingRNN:
    name = "rnn_adding"

    def __init__(self, T=40, hidden=32, batch=32, n_val=1000, data_seed=0, **_):
        self.T, self.H, self.batch = T, hidden, batch
        self.val = self.sample(n_val, np.random.default_rng(10_000 + data_seed))
        self.output_layer = ("Why", "by")
        # Mean-squared error of always predicting 1.0 (the mean target): the "learned nothing" level.
        self.trivial_loss = float(np.mean((self.val[1] - 1.0) ** 2))

    def sample(self, n, rng):
        """Each step has (value in [0,1], marker). One marker in each half; target = sum of the 2 marked values."""
        T = self.T
        u = rng.random((n, T))
        m = np.zeros((n, T))
        rows = np.arange(n)
        m[rows, rng.integers(0, T // 2, size=n)] = 1.0
        m[rows, rng.integers(T // 2, T, size=n)] = 1.0
        x = np.stack([u, m], axis=2)
        y = np.sum(u * m, axis=1, keepdims=True)
        return x, y

    def init_params(self, rng):
        H = self.H
        return {
            "Wxh": rng.normal(0, 1 / np.sqrt(2), (2, H)),
            "Whh": orthogonal(H, rng),
            "bh": np.zeros(H),
            "Why": rng.normal(0, 1 / np.sqrt(H), (H, 1)),
            "by": np.zeros(1),
        }

    def train_batch(self, rng):
        return self.sample(self.batch, rng)

    def loss_and_grads(self, p, x, y, need_grad=True):
        n, T, _ = x.shape
        h = np.zeros((n, self.H))
        hs = [h]
        for t in range(T):
            h = np.tanh(x[:, t, :] @ p["Wxh"] + h @ p["Whh"] + p["bh"])
            hs.append(h)
        diff = h @ p["Why"] + p["by"] - y
        loss = float(np.mean(diff ** 2))
        if not need_grad:
            return loss, None
        dy = 2.0 * diff / n
        g = {k: np.zeros_like(v) for k, v in p.items()}
        g["Why"] = hs[-1].T @ dy
        g["by"] = dy.sum(axis=0)
        dh = dy @ p["Why"].T
        for t in reversed(range(T)):          # backprop through time
            da = dh * (1.0 - hs[t + 1] ** 2)
            g["Wxh"] += x[:, t, :].T @ da
            g["Whh"] += hs[t].T @ da
            g["bh"] += da.sum(axis=0)
            dh = da @ p["Whh"].T
        return loss, g

    def evaluate(self, p):
        loss, _ = self.loss_and_grads(p, *self.val, need_grad=False)
        return {"val_loss": loss}


class DigitsMLP:
    name = "mlp_digits"

    def __init__(self, hidden=128, depth=4, batch=64, n_val=360, data_seed=0, **_):
        from sklearn.datasets import load_digits
        X, y = load_digits(return_X_y=True)
        X = X / 16.0
        idx = np.random.default_rng(data_seed).permutation(len(X))
        self.Xv, self.yv = X[idx[:n_val]], y[idx[:n_val]]
        self.Xt, self.yt = X[idx[n_val:]], y[idx[n_val:]]
        self.dims = [64] + [hidden] * depth + [10]
        self.L = len(self.dims) - 1
        self.batch = batch
        self.output_layer = (f"W{self.L - 1}", f"b{self.L - 1}")
        self.trivial_loss = float(np.log(10.0))   # cross-entropy of a uniform guess

    def init_params(self, rng):
        p = {}
        for i in range(self.L):
            fin, fout = self.dims[i], self.dims[i + 1]
            p[f"W{i}"] = rng.normal(0, np.sqrt(2.0 / fin), (fin, fout))   # He init
            p[f"b{i}"] = np.zeros(fout)
        return p

    def train_batch(self, rng):
        j = rng.integers(0, len(self.Xt), size=self.batch)
        return self.Xt[j], self.yt[j]

    def loss_and_grads(self, p, X, y, need_grad=True):
        a, acts = X, [X]
        for i in range(self.L - 1):
            a = np.maximum(a @ p[f"W{i}"] + p[f"b{i}"], 0.0)
            acts.append(a)
        z = a @ p[f"W{self.L - 1}"] + p[f"b{self.L - 1}"]
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        n = len(y)
        loss = float(-np.mean(logp[np.arange(n), y]))
        if not need_grad:
            return loss, logp
        dz = np.exp(logp)
        dz[np.arange(n), y] -= 1.0
        dz /= n
        g = {}
        for i in reversed(range(self.L)):
            g[f"W{i}"] = acts[i].T @ dz
            g[f"b{i}"] = dz.sum(axis=0)
            if i > 0:
                dz = (dz @ p[f"W{i}"].T) * (acts[i] > 0)
        return loss, g

    def evaluate(self, p):
        loss, logp = self.loss_and_grads(p, self.Xv, self.yv, need_grad=False)
        acc = float(np.mean(np.argmax(logp, axis=1) == self.yv)) if np.all(np.isfinite(logp)) else float("nan")
        return {"val_loss": loss, "val_acc": acc}


def make_task(name, cfg):
    t = cfg["tasks"][name]
    if name == "rnn_adding":
        return AddingRNN(**t)
    if name == "mlp_digits":
        return DigitsMLP(**t)
    raise ValueError(name)
