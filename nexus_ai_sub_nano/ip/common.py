# Copyright (c) 2026 Joshua Almeida
"""Shared helpers: synthetic IP generation and scoring."""
from __future__ import annotations

import numpy as np

MODES = ("header", "radio", "image")
IP_DISTS = ("mixed", "uniform")

# First octets used for the "public" part of the structured distribution.
_RESERVED_FIRST = {0, 10, 127, 169, 172, 192, 224, 225, 226, 227, 228, 229, 230,
                   231, 232, 233, 234, 235, 236, 237, 238, 239}
PUBLIC_FIRST = np.array([a for a in range(1, 224) if a not in _RESERVED_FIRST],
                        dtype=np.uint8)


def random_ips(rng: np.random.Generator, n: int, dist: str = "mixed") -> np.ndarray:
    """Return ``(n, 4)`` uint8 synthetic IPv4 addresses.

    ``uniform``: every octet uniform in 0..255.
    ``mixed``: half uniform, half structured (192.168/16, 10/8, 172.16/12 or a
    public-looking first octet). The structure is a prior the models can learn,
    so ``uniform`` is the honest "no prior" check.
    """
    if dist not in IP_DISTS:
        raise ValueError(f"ip dist must be one of {IP_DISTS}")
    ips = rng.integers(0, 256, size=(n, 4), dtype=np.int64)
    if dist == "uniform":
        return ips.astype(np.uint8)
    structured = rng.random(n) < 0.5
    pick = rng.random(n)
    s = np.empty((n, 4), np.int64)
    s[:, 2:] = rng.integers(0, 256, size=(n, 2))
    s[:, 0] = PUBLIC_FIRST[rng.integers(0, len(PUBLIC_FIRST), n)]
    s[:, 1] = rng.integers(0, 256, n)
    m = pick < 0.40  # 192.168.x.y
    s[m, 0], s[m, 1] = 192, 168
    m = (pick >= 0.40) & (pick < 0.65)  # 10.x.y.z
    s[m, 0] = 10
    m = (pick >= 0.65) & (pick < 0.75)  # 172.16-31.x.y
    s[m, 0], s[m, 1] = 172, rng.integers(16, 32, int(m.sum()))
    ips[structured] = s[structured]
    return ips.astype(np.uint8)


def ips_to_bits(ips: np.ndarray) -> np.ndarray:
    """``(n, 4k)`` uint8 octets -> ``(n, 32k)`` float32 bits (MSB first)."""
    return np.unpackbits(np.asarray(ips, np.uint8), axis=1).astype(np.float32)


def bits_to_ips(bits: np.ndarray) -> np.ndarray:
    """``(n, 32k)`` array of 0/1 (or booleans) -> ``(n, 4k)`` uint8 octets."""
    return np.packbits(np.asarray(bits).astype(np.uint8), axis=1)


def score_ips(pred: np.ndarray, true: np.ndarray) -> dict:
    """Exact-IP and per-octet accuracy for ``(n, 4k)`` octet arrays.

    ``exact`` counts every IP (4 octets) separately, so a header with a source
    and a destination contributes two IPs. ``octet`` is the fraction of single
    octets that are right.
    """
    pred = np.asarray(pred)
    true = np.asarray(true)
    n, w = true.shape
    ok = pred == true
    exact = ok.reshape(n, w // 4, 4).all(axis=2)
    return {"exact": float(exact.mean()), "octet": float(ok.mean())}


def ip_str(octets) -> str:
    return ".".join(str(int(o)) for o in octets)
