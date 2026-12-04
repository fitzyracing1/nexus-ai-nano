#!/usr/bin/env python3
# Copyright (c) 2026 Joshua Almeida
"""Encode the three winning seed-sweep models and pack them into .sbl1 files.

Rebuilds weights from the trained MNIST MLP cached by subbit (or trains it
the same way the sweep did: init seed 0, 3,000 Adam steps), compresses with
each winning ``base_seed``, fine-tunes scales and biases for 600 steps, and
writes ``nexus_ai_sub_nano/models/{setting}.sbl1`` plus ``manifest.json``.

This script is how the shipped files were produced. It is not needed to load
or run the package.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

# Match the sweep's single-thread BLAS setting so fine-tune matches closely.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from subbit.data import load_mnist  # noqa: E402
from subbit.nn import MLP, bit_report as subbit_bit_report  # noqa: E402
from subbit.nn import compress, finetune_scales, train  # noqa: E402

from nexus_ai_sub_nano.pack import bit_report, dumps_model  # noqa: E402

# Winning rows from fitzyracing1/subbit-seeds LEADERBOARD.md (first sweep).
WINNERS = [
    {"setting": "0.53", "block": 32, "seed_bits": 12, "scale_bits": 4,
     "stages": 1, "search": True, "base_seed": 1587, "leaderboard_acc": 0.9701},
    {"setting": "0.28", "block": 64, "seed_bits": 12, "scale_bits": 4,
     "stages": 1, "search": True, "base_seed": 117, "leaderboard_acc": 0.9469},
    {"setting": "0.09", "block": 256, "seed_bits": 12, "scale_bits": 4,
     "stages": 1, "search": True, "base_seed": 407, "leaderboard_acc": 0.8804},
]

FT_STEPS = 600
FT_LR = 3e-3
FT_SEED = 0
TRAIN_STEPS = 3000
TRAIN_BATCH = 128
TRAIN_LR = 1e-3
INIT_SEED = 0
HIDDEN = [256, 128, 10]


def load_target():
    Xtr, ytr, Xte, yte, dname = load_mnist()
    if dname != "mnist":
        raise SystemExit(
            f"need real MNIST to build the shipped models, got {dname!r}"
        )
    model = MLP([Xtr.shape[1], *HIDDEN])
    cache_name = f"mlp_{dname}"
    # Train the same way as subbit.benchmarks.common.cached_model / the sweep.
    from subbit.data import data_dir
    import numpy as np
    path = data_dir() / f"{cache_name}.npz"
    if path.exists():
        p = dict(np.load(path))
        print(f"loaded cached MLP from {path}", flush=True)
    else:
        print(f"training MLP for {TRAIN_STEPS} steps (no cache at {path})",
              flush=True)
        p = train(model, model.init(INIT_SEED), Xtr, ytr,
                  steps=TRAIN_STEPS, batch=TRAIN_BATCH, lr=TRAIN_LR)
        np.savez(path, **p)
    return model, p, Xtr, ytr, Xte, yte


def build_one(model, p, Xtr, ytr, Xte, yte, winner) -> dict:
    t0 = time.perf_counter()
    codes, _q = compress(
        model, p, winner["block"], winner["seed_bits"], winner["scale_bits"],
        winner["stages"], base_seed=winner["base_seed"], search=winner["search"],
    )
    post = model.evaluate(_q, Xte, yte)["acc"]
    cur, q2 = finetune_scales(
        model, p, codes, Xtr, ytr, steps=FT_STEPS, lr=FT_LR, seed=FT_SEED,
    )
    ft = model.evaluate(q2, Xte, yte)
    others = {k: q2[k] for k in q2 if k not in cur}
    # Confirm subbit's accounting and ours agree.
    theirs = subbit_bit_report(model, p, cur)
    ours = bit_report(cur, others)
    if theirs["stored_bits"] != ours["stored_bits"]:
        raise RuntimeError(
            f"bit accounting mismatch: subbit={theirs} lite={ours}"
        )
    blob = dumps_model(
        winner["setting"], model.sizes, cur, others,
        meta={"base_seed": winner["base_seed"], "ft_steps": FT_STEPS},
    )
    out_dir = ROOT / "nexus_ai_sub_nano" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{winner['setting']}.sbl1"
    path.write_bytes(blob)
    elapsed = time.perf_counter() - t0
    built = {
        "setting": winner["setting"],
        "base_seed": winner["base_seed"],
        "block": winner["block"],
        "seed_bits": winner["seed_bits"],
        "scale_bits": winner["scale_bits"],
        "stages": winner["stages"],
        "ft_steps": FT_STEPS,
        "file": f"nexus_ai_sub_nano/models/{winner['setting']}.sbl1",
        "file_bytes": len(blob),
        "stored_bits": int(ours["stored_bits"]),
        "stored_bytes": (ours["stored_bits"] + 7) // 8,
        "bits_per_weight": round(float(ours["bits_per_weight"]), 5),
        "params": int(ours["params"]),
        "acc_post": float(post),
        "acc_finetuned": float(ft["acc"]),
        "leaderboard_acc": winner["leaderboard_acc"],
        "acc_delta": float(ft["acc"]) - winner["leaderboard_acc"],
        "secs": round(elapsed, 3),
    }
    print(
        f"{winner['setting']}: file={len(blob)} bytes  "
        f"stored={built['stored_bytes']} bytes  "
        f"bpw={built['bits_per_weight']:.5f}  "
        f"acc={100 * ft['acc']:.2f}%  "
        f"leaderboard={100 * winner['leaderboard_acc']:.2f}%  "
        f"delta={100 * built['acc_delta']:+.2f}  "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    return built


def main() -> int:
    model, p, Xtr, ytr, Xte, yte = load_target()
    fp32 = model.evaluate(p, Xte, yte)["acc"]
    print(f"fp32 test accuracy {100 * fp32:.2f}%", flush=True)
    rows = [build_one(model, p, Xtr, ytr, Xte, yte, w) for w in WINNERS]
    manifest = {
        "source_sweep": "https://github.com/fitzyracing1/subbit-seeds",
        "codec": "https://github.com/fitzyracing1/subbit",
        "architecture": model.sizes,
        "fp32_acc": float(fp32),
        "ft_steps": FT_STEPS,
        "ft_lr": FT_LR,
        "ft_seed": FT_SEED,
        "models": {r["setting"]: r for r in rows},
    }
    path = ROOT / "nexus_ai_sub_nano" / "models" / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
