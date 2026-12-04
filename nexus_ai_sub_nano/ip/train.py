# Copyright (c) 2026 Joshua Almeida
"""Train, seed-search, fine-tune and pack the three IP-recovery models.

Everything is trained on synthetic data streamed from this package. Seeds are
chosen on a held-out validation set (fixed rng), never on the test rows used by
``evaluate_mode``. ``python scripts/train_ip.py`` is a thin wrapper.
"""
from __future__ import annotations

import time

import numpy as np
from . import header as H
from . import image as I
from . import radio as R
from .common import bits_to_ips
from .net import BitMLP, SoftmaxMLP, forward, pack_net, seed_sweep, train_fp32
from .evaluate import _size_info
from .net import SeedNet
from ..pack import loads_model

CONFIG = {
    "header": dict(mod=H, model=BitMLP, steps=12000, batch=256, lr=2e-3,
                   val_n=4000, pool_n=30000, ft_steps=3000, ft_lr=3e-4,
                   blocks=(32, 16)),
    "radio": dict(mod=R, model=BitMLP, steps=12000, batch=256, lr=2e-3,
                  val_n=4000, pool_n=30000, ft_steps=3000, ft_lr=3e-4,
                  blocks=(32, 16, 8)),
    "image": dict(mod=I, model=SoftmaxMLP, steps=15000, batch=384, lr=2e-3,
                  val_n=1500, pool_n=2500, ft_steps=3000, ft_lr=3e-4,
                  blocks=(32, 16, 8)),
}


def new_model(mode):
    """A residual model with the mode's fixed front-end and a small last layer."""
    cfg = CONFIG[mode]
    model = cfg["model"](cfg["mod"].SIZES)
    model.skip = cfg["mod"].skip
    p = model.init(seed=0)
    last = f"W{len(model.sizes) - 2}"
    p[last] = (p[last] * 0.1).astype(np.float32)
    return model, p


def _make_sampler(mode, ip_dist="mixed"):
    mod = CONFIG[mode]["mod"]
    if mode == "image":
        return lambda rng, n: mod.sample_train(rng, max(1, n // 12), ip_dist)
    return lambda rng, n: mod.sample_train(rng, n, ip_dist)


def make_metric(mode, X, y):
    """Validation score: exact-IP accuracy of the decoded parameters."""
    cfg = CONFIG[mode]
    mod = cfg["mod"]
    sizes = mod.SIZES
    if mode == "image":
        d = y.reshape(-1, 4, 3)
        true_ips = (d[:, :, 0] * 100 + d[:, :, 1] * 10 + d[:, :, 2]).astype(np.uint8)
        return lambda p: float((I.decode(forward(sizes, p, X, mod.skip)) == true_ips)
                               .all(axis=1).mean())
    true_ips = bits_to_ips(y)
    w = true_ips.shape[1]
    dec = mod.decode
    return lambda p: float((dec(forward(sizes, p, X, mod.skip)) == true_ips)
                           .reshape(len(X), w // 4, 4).all(axis=2).mean())


def build_mode(mode, n_seeds=8, steps=None, ft_steps=None, block=None, seed_bits=12,
               scale_bits=4, log=print):
    """Train one mode. Returns ``(sbl1 bytes, manifest entry)``."""
    cfg = CONFIG[mode]
    mod = cfg["mod"]
    steps = steps or cfg["steps"]
    ft_steps = ft_steps or cfg["ft_steps"]
    ft_lr = cfg["ft_lr"]
    sampler = _make_sampler(mode)
    model, p = new_model(mode)
    t0 = time.perf_counter()
    log(f"[{mode}] fp32 training, {steps} steps")
    train_fp32(model, p, sampler, steps, batch=cfg["batch"], lr=cfg["lr"], seed=1,
               log_every=max(1, steps // 5))
    Xv, yv = sampler(np.random.default_rng(10_001), cfg["val_n"])
    metric = make_metric(mode, Xv, yv)
    fp32_val = metric(p)
    log(f"[{mode}] fp32 validation exact-IP {fp32_val:.4f}  ({time.perf_counter() - t0:.0f}s)")
    pool = sampler(np.random.default_rng(20_002), cfg["pool_n"])
    zero = {k: np.zeros_like(v) for k, v in p.items()}
    front_end_val = metric(zero)
    log(f"[{mode}] front-end only (zero MLP) validation exact-IP {front_end_val:.4f}")
    blocks = [block] if block else list(cfg["blocks"])
    results = {}
    for blk in blocks:
        log(f"[{mode}] seed sweep, block {blk}")
        best, rows = seed_sweep(model, p, pool, metric, n_seeds, block=blk,
                                seed_bits=seed_bits, scale_bits=scale_bits,
                                ft_steps=ft_steps, ft_lr=ft_lr, log=log)
        results[blk] = (best, rows)
    top = max(b["val"] for b, _ in results.values())
    # Smallest model (largest block) within 1 point of the best validation score.
    block = max(blk for blk, (b, _) in results.items() if b["val"] >= top - 0.01)
    best, rows = results[block]
    log(f"[{mode}] chose block {block}: val {best['val']:.4f} (best over blocks {top:.4f})")
    blob = pack_net(mode, mod.SIZES, best, ft_steps)
    net = SeedNet(loads_model(blob), len(blob))
    # Validation score of the file we are shipping (must equal the sweep's score).
    shipped = metric(net.params)
    entry = {
        "mode": mode, "architecture": mod.SIZES, "block": block,
        "blocks_tried": blocks, "val_exact_front_end_only": front_end_val,
        "val_exact_best_by_block": {str(k): v[0]["val"] for k, v in results.items()},
        "seed_bits": seed_bits, "scale_bits": scale_bits, "stages": 1,
        "ft_steps": ft_steps, "ft_lr": ft_lr, "train_steps": steps, "seeds_tried": n_seeds,
        "best_base_seed": best["base_seed"],
        "val_exact_fp32": fp32_val, "val_exact_seedcoded": shipped,
        "val_exact_by_seed": [r["val"] for r in rows],
        "file": f"nexus_ai_sub_nano/ip/models/{mode}.sbl1",
        **_size_info(net),
    }
    return blob, entry
