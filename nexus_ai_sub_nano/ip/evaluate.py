# Copyright (c) 2026 Joshua Almeida
"""Evaluate the three IP-recovery models against their baselines."""
from __future__ import annotations

import json

import numpy as np

from . import header as H
from . import image as I
from . import radio as R
from .common import MODES, score_ips
from .net import SeedNet, load_net, model_path

_MODE_ID = {"header": 1, "radio": 2, "image": 3}


def load_task_model(mode: str) -> SeedNet:
    """Load the shipped seed-coded model for ``header``, ``radio`` or ``image``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return load_net(model_path(mode))


def _size_info(net: SeedNet) -> dict:
    return {"file_bytes": net.file_bytes, "stored_bytes": net.stored_bytes,
            "stored_bits": net.stored_bits, "bits_per_weight": net.bits_per_weight,
            "params": net.n_params, "base_seed": int(net.meta.get("base_seed", 0))}


def evaluate_mode(mode, n=500, seed=0, ip_dist="mixed", net=None,
                  modulations=("bpsk", "qpsk")) -> dict:
    """Score the model and baseline(s) on ``n`` fresh synthetic samples per row.

    Returns ``{"mode", "ip_dist", "n", "model": size info, "rows": [...]}``.
    Each row has a ``condition`` and ``baseline`` / ``model`` dicts with
    ``exact`` (IPs fully right) and ``octet`` (octets right). Header rows also
    carry ``raw`` (read bytes as received, no repair) and image rows carry
    ``model_argmax`` (model digits without the octet<=255 read-out).
    """
    net = net or load_task_model(mode)
    rows = []

    def rng_for(i, extra=0):
        return np.random.default_rng([seed, _MODE_ID[mode], i, extra])

    if mode == "header":
        for i, (kind, level, label) in enumerate(H.LEVELS):
            d = H.sample_eval(rng_for(i), n, kind, level, ip_dist)
            rows.append({
                "group": "header", "condition": label,
                "raw": score_ips(H.raw_read(d["recv"]), d["true"]),
                "baseline": score_ips(H.baseline(d["recv"], d["erased"], seed), d["true"]),
                "front_end": score_ips(H.front_end_only(d["X"]), d["true"]),
                "model": score_ips(H.decode(net.logits(d["X"])), d["true"]),
            })
    elif mode == "radio":
        for m, mod in enumerate(modulations):
            for i, (label, ch) in enumerate(R.LEVELS):
                d = R.sample_eval(rng_for(i, m), n, mod == "qpsk", ip_dist, **ch)
                rows.append({
                    "group": mod.upper(), "condition": label,
                    "baseline": score_ips(R.baseline(d["y"]), d["true"]),
                    "front_end": score_ips(R.front_end_only(d["X"]), d["true"]),
                    "model": score_ips(R.decode(net.logits(d["X"])), d["true"]),
                })
    elif mode == "image":
        for i, (label, _) in enumerate(I.LEVELS):
            d = I.sample_eval(rng_for(i), n, label, ip_dist)
            lg = net.logits(d["X"])
            rows.append({
                "group": "image", "condition": label,
                "baseline": score_ips(I.baseline(d["img"]), d["true"]),
                "model_argmax": score_ips(I.argmax_tokens(lg), d["true"]),
                "model": score_ips(I.decode(lg), d["true"]),
            })
    else:
        raise ValueError(f"mode must be one of {MODES}")
    return {"mode": mode, "ip_dist": ip_dist, "n": n, "seed": seed,
            "model": _size_info(net), "rows": rows}


def _pc(x):
    return f"{100 * x:.1f}"


# Column order and headings per mode: (row key, heading).
_COLUMNS = {
    "header": [("raw", "raw read"), ("baseline", "checksum baseline"),
               ("front_end", "front-end only"), ("model", "model")],
    "radio": [("baseline", "hard-decision baseline"), ("front_end", "front-end only"),
              ("model", "model")],
    "image": [("baseline", "template baseline"), ("model_argmax", "model, digit argmax"),
              ("model", "model, octet read-out")],
}


def format_table(result: dict, markdown: bool = False) -> str:
    """Render ``evaluate_mode`` output as a text or Markdown table.

    Every cell is ``exact / per-octet`` accuracy in percent.
    """
    mode = result["mode"]
    rows = result["rows"]
    cols = _COLUMNS[mode]
    heads = ["condition"] + [h for _, h in cols]

    def cells(r):
        return [r["condition"]] + [f"{_pc(r[k]['exact'])} / {_pc(r[k]['octet'])}"
                                   for k, _ in cols]

    lines = []
    groups = []
    for r in rows:
        if r["group"] not in groups:
            groups.append(r["group"])
    for g in groups:
        body = [cells(r) for r in rows if r["group"] == g]
        title = {"header": "IPv4 header", "image": "rendered image"}.get(g, g)
        note = (f"{result['ip_dist']} IPs, n={result['n']} per row, "
                "cells are exact-IP % / per-octet %")
        if markdown:
            lines.append(f"**{title}** ({note})")
            lines.append("")
            lines.append("| " + " | ".join(heads) + " |")
            lines.append("|" + "---|" * len(heads))
            lines += ["| " + " | ".join(b) + " |" for b in body]
            lines.append("")
        else:
            widths = [max(len(h), *(len(b[i]) for b in body)) for i, h in enumerate(heads)]
            lines.append(f"[{mode}] {title}  ({note})")
            lines.append("  ".join(h.ljust(widths[i]) for i, h in enumerate(heads)))
            for b in body:
                lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(b)))
            lines.append("")
    m = result["model"]
    lines.append(f"model size: {m['file_bytes']} bytes on disk, {m['stored_bytes']} bytes "
                 f"stored ({m['stored_bits']} bits), {m['params']} parameters, "
                 f"{m['bits_per_weight']:.5f} bits/weight, base_seed {m['base_seed']}")
    return "\n".join(lines)


def dumps_results(results) -> str:
    return json.dumps(results, indent=2) + "\n"


def demo(mode: str, net=None, seed: int = 0, ip_dist: str = "mixed") -> str:
    """Corrupt one synthetic example and show what each reader recovers."""
    from .common import ip_str

    net = net or load_task_model(mode)
    rng = np.random.default_rng([seed, _MODE_ID[mode], 99])
    out = []
    if mode == "header":
        d = H.sample_eval(rng, 1, "flip", 0.02, ip_dist)
        t, r = d["true"][0], H.raw_read(d["recv"])[0]
        b = H.baseline(d["recv"], d["erased"], seed)[0]
        m = H.decode(net.logits(d["X"]))[0]
        out.append("synthetic IPv4 header with random bit flips (BER 2%)")
        out.append(f"checksum syndrome of the received header: 0x{int(H.syndrome(d['recv'])[0]):04x}"
                   " (0 means intact)")
        for name, v in (("true", t), ("as received", r), ("checksum baseline", b),
                        ("model", m)):
            out.append(f"  {name:<18} src {ip_str(v[:4]):<15}  dst {ip_str(v[4:])}")
    elif mode == "radio":
        d = R.sample_eval(rng, 1, False, ip_dist, snr_db=3.0, nb_amp=0.8)
        t = d["true"][0]
        b = R.baseline(d["y"])[0]
        m = R.decode(net.logits(d["X"]))[0]
        out.append("synthetic BPSK frame, 3 dB AWGN plus a simulated tone jammer (a=0.8)")
        for name, v in (("true", t), ("hard-decision baseline", b), ("model", m)):
            out.append(f"  {name:<22} {ip_str(v)}")
    else:
        label = "blur 0.8, noise 0.30"
        label = [k for k, _ in I.LEVELS][3]
        d = I.sample_eval(rng, 1, label, ip_dist)
        lg = net.logits(d["X"])
        t = d["true"][0]
        b = I.baseline(d["img"])[0]
        m = I.decode(lg)[0]
        out.append(f"synthetic rendered IP text, degraded ({label})")
        shades = " .:-=+*#%@"
        for row in d["img"][0]:
            out.append("  " + "".join(shades[int(np.clip(v, 0, 0.999) * 10)] for v in row))
        for name, v in (("true", t), ("template baseline", b), ("model", m)):
            out.append(f"  {name:<18} {'.'.join(str(int(o)) for o in v)}")
    return "\n".join(out)
