# Copyright (c) 2026 Joshua Almeida
"""CLI: evaluate a packed lite model on the MNIST test set."""
from __future__ import annotations

import argparse

from .model import SETTINGS, LiteModel, available_settings, load, load_manifest


def _pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _print_one(model: LiteModel, acc: float | None, leaderboard: float | None) -> None:
    print(f"setting            {model.setting}")
    print(f"architecture       {'-'.join(str(s) for s in model.sizes)}")
    print(f"base_seed          {model.base_seed}")
    print(f"block              {model.block}")
    print(f"file               {model.path}")
    print(f"file size          {model.file_bytes} bytes")
    print(f"stored size        {model.stored_bytes} bytes "
          f"({model.stored_bits} bits)")
    print(f"bits per weight    {model.bits_per_weight:.5f}")
    if acc is not None:
        print(f"test accuracy      {_pct(acc)}")
        if leaderboard is not None:
            delta = 100.0 * (acc - leaderboard)
            print(f"leaderboard        {_pct(leaderboard)} "
                  f"(delta {delta:+.2f} points)")


def _mnist():
    from subbit.data import load_mnist
    Xtr, ytr, Xte, yte, dname = load_mnist()
    if dname != "mnist":
        raise SystemExit(
            "MNIST was not available (loader fell back to another dataset). "
            "Download failed or $SUBBIT_DATA is unset; cannot score the test set."
        )
    return Xte, yte


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="nexus-ai-sub-nano",
        description="Nexus AI Sub Nano: load a seed-coded MNIST digit model and (by default) "
                    "score it on the official test set.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="evaluate on the MNIST test set")
    ev.add_argument("--setting", default="all",
                    help="0.53, 0.28, 0.09, all, or a path to a .sbl1 file")
    ev.add_argument("--no-download", action="store_true",
                    help="only print stored size; skip the test-set pass")

    pr = sub.add_parser("predict", help="predict classes for a raw image file")
    pr.add_argument("image", help="path to a 784-float or 28x28 numpy .npy image")
    pr.add_argument("--setting", default="0.53")

    ls = sub.add_parser("list", help="list shipped models and their stored sizes")

    args = parser.parse_args(argv)
    if args.cmd == "list":
        manifest = load_manifest().get("models", {})
        print(f"{'setting':<8} {'seed':>6} {'block':>6} {'file_bytes':>12} "
              f"{'stored_bytes':>13} {'bpw':>8} {'leaderboard':>12}")
        for name in available_settings():
            m = load(name)
            info = manifest.get(name, {})
            lb = info.get("leaderboard_acc")
            lb_s = _pct(lb) if lb is not None else "n/a"
            print(f"{m.setting:<8} {m.base_seed:>6} {m.block:>6} {m.file_bytes:>12} "
                  f"{m.stored_bytes:>13} {m.bits_per_weight:>8.5f} {lb_s:>12}")
        return 0

    if args.cmd == "predict":
        import numpy as np
        image = np.load(args.image)
        model = load(args.setting)
        pred = model.predict(image)
        proba = model.predict_proba(image)
        for i, (yhat, p) in enumerate(zip(pred, proba)):
            print(f"{i}: {int(yhat)}  p={p[yhat]:.4f}")
        return 0

    # eval
    names = list(available_settings()) if args.setting in {"all", "*"} else [args.setting]
    Xte = yte = None
    if not args.no_download:
        Xte, yte = _mnist()
    manifest = load_manifest().get("models", {})
    rc = 0
    for i, name in enumerate(names):
        if i:
            print()
        model = load(name)
        acc = None
        if Xte is not None:
            acc = model.evaluate(Xte, yte)["acc"]
        info = manifest.get(model.setting, {})
        _print_one(model, acc, info.get("leaderboard_acc"))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
