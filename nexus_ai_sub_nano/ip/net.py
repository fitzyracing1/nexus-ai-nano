# Copyright (c) 2026 Joshua Almeida
"""Seed-coded MLPs: the BitMLP trainer, the packed-file loader, and the seed sweep."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from subbit.codec import decode
from subbit.nn import MLP, Adam, _softmax_ce, compress, finetune_scales

from ..pack import bit_report, dumps_model, loads_model

MODELS_DIR = Path(__file__).resolve().parent / "models"


class BitMLP(MLP):
    """Residual MLP with independent sigmoid outputs (one per bit), BCE loss.

    Logits are ``skip(X) + mlp(X)``. ``skip`` is the mode's fixed front-end
    (code, no stored weights); the MLP learns the correction on top of it.
    """

    skip = None

    def _logits(self, p, X):
        acts = [X]
        h = X
        L = len(self.sizes) - 1
        for i in range(L):
            h = h @ p[f"W{i}"] + p[f"b{i}"]
            if i < L - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        if self.skip is not None:
            acts[-1] = h = h + self.skip(X)
        return acts

    def logits(self, p, X):
        return self._logits(p, np.asarray(X, np.float32))[-1]

    def _backprop(self, p, acts, d):
        L = len(self.sizes) - 1
        g = {}
        for i in reversed(range(L)):
            g[f"W{i}"] = acts[i].T @ d
            g[f"b{i}"] = d.sum(axis=0)
            if i > 0:
                d = (d @ p[f"W{i}"].T) * (acts[i] > 0)
        return g

    def loss_grads(self, p, X, y):
        acts = self._logits(p, X)
        z = acts[-1]
        n = len(X)
        loss = float((np.logaddexp(0.0, np.clip(z, -60, 60)) - y * z).sum(axis=1).mean())
        d = (1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))) - y) / n
        return loss, self._backprop(p, acts, d)


class SoftmaxMLP(BitMLP):
    """Same residual structure with a softmax / cross-entropy head."""

    def loss_grads(self, p, X, y):
        acts = self._logits(p, X)
        loss, d = _softmax_ce(acts[-1], y)
        return loss, self._backprop(p, acts, d)

    def evaluate(self, p, X, y, batch=4096):
        correct = 0
        for s in range(0, len(X), batch):
            correct += int((self.logits(p, X[s:s + batch]).argmax(1) == y[s:s + batch]).sum())
        return {"acc": correct / len(X)}


def skip_for(mode):
    """The fixed front-end of a mode (``None`` for an unknown name)."""
    if mode == "header":
        from . import header
        return header.skip
    if mode == "radio":
        from . import radio
        return radio.skip
    if mode == "image":
        from . import image
        return image.skip
    return None


def forward(sizes, params, X, skip=None, batch=8192):
    """ReLU MLP forward pass plus the optional fixed front-end. Returns logits."""
    X = np.asarray(X, np.float32)
    outs = []
    L = len(sizes) - 1
    for s in range(0, len(X), batch):
        xb = X[s:s + batch]
        h = xb
        for i in range(L):
            h = h @ params[f"W{i}"] + params[f"b{i}"]
            if i < L - 1:
                h = np.maximum(h, 0)
        outs.append(h + skip(xb) if skip is not None else h)
    return np.concatenate(outs) if outs else np.zeros((0, sizes[-1]), np.float32)


class SeedNet:
    """A packed ``.sbl1`` MLP whose weights are rebuilt from seeds at load time."""

    def __init__(self, parsed: dict, file_bytes: int, path=None):
        self.setting = parsed["setting"]
        self.sizes = list(parsed["sizes"])
        self.codes = parsed["codes"]
        self.others = parsed["others"]
        self.meta = parsed["meta"]
        self.file_bytes = file_bytes
        self.path = path
        self.params = dict(self.others)
        for name, code in self.codes.items():
            self.params[name] = decode(code)
        self.report = bit_report(self.codes, self.others)

    @property
    def stored_bits(self) -> int:
        return int(self.report["stored_bits"])

    @property
    def stored_bytes(self) -> int:
        return (self.stored_bits + 7) // 8

    @property
    def bits_per_weight(self) -> float:
        return float(self.report["bits_per_weight"])

    @property
    def n_params(self) -> int:
        return int(self.report["params"])

    def logits(self, X, batch: int = 8192) -> np.ndarray:
        """Front-end plus the rebuilt MLP: ``skip(X) + mlp(X)``."""
        return forward(self.sizes, self.params, X, skip_for(self.setting), batch)


def load_net(path) -> SeedNet:
    path = Path(path)
    data = path.read_bytes()
    return SeedNet(loads_model(data), len(data), path)


def model_path(mode: str) -> Path:
    return MODELS_DIR / f"{mode}.sbl1"


def clip_weights(model, p, factor):
    """Clamp each weight matrix to ``factor`` x its He-init std (fan_in based).

    The codec's scale grid spans [-max, max] of a whole tensor, so a few large
    weights waste it. Clipping keeps the weights quantiser-friendly.
    """
    for i, fan_in in enumerate(model.sizes[:-1]):
        lim = factor * np.sqrt(2.0 / fan_in)
        np.clip(p[f"W{i}"], -lim, lim, out=p[f"W{i}"])


def train_fp32(model, p, sample, steps, batch=256, lr=2e-3, seed=0, log_every=0,
               clip=4.0):
    """Stream fresh synthetic batches; cosine learning-rate decay to lr/20."""
    rng = np.random.default_rng(seed)
    opt = Adam(lr)
    for t in range(steps):
        opt.lr = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t / max(1, steps))))
        X, y = sample(rng, batch)
        loss, g = model.loss_grads(p, X, y)
        opt.step(p, g)
        if clip:
            clip_weights(model, p, clip)
        if log_every and t % log_every == 0:
            print(f"  step {t} loss {loss:.4f}", flush=True)
    return p


def seed_sweep(model, p_fp, pool, metric, n_seeds, block=32, seed_bits=12,
               scale_bits=4, stages=1, ft_steps=1500, ft_lr=3e-3, ft_batch=256,
               first_seed=0, log=print):
    """Try ``n_seeds`` codec base seeds; keep the best one *on validation data*.

    ``pool`` is ``(X, y)`` used to fine-tune scales. ``metric(params)`` scores a
    decoded parameter dict on held-out validation data (higher is better).
    Returns ``(best, rows)``, where ``best`` has ``codes``, ``others`` and ``q``.
    """
    X, y = pool
    rows, best = [], None
    for base_seed in range(first_seed, first_seed + n_seeds):
        t0 = time.perf_counter()
        codes, _ = compress(model, p_fp, block, seed_bits, scale_bits, stages,
                            base_seed=base_seed, search=True)
        cur, q = finetune_scales(model, p_fp, codes, X, y, steps=ft_steps,
                                 lr=ft_lr, batch=ft_batch, seed=0)
        score = float(metric(q))
        rows.append({"base_seed": base_seed, "val": score,
                     "secs": round(time.perf_counter() - t0, 2)})
        log(f"  seed {base_seed:3d}  val {score:.4f}  ({rows[-1]['secs']}s)")
        if best is None or score > best["val"]:
            others = {k: q[k] for k in q if k not in cur}
            best = {"base_seed": base_seed, "val": score, "codes": cur,
                    "others": others, "q": q}
    return best, rows


def pack_net(mode, sizes, best, ft_steps) -> bytes:
    return dumps_model(mode, sizes, best["codes"], best["others"],
                       meta={"base_seed": best["base_seed"], "ft_steps": ft_steps})
