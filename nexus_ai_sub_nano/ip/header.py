# Copyright (c) 2026 Joshua Almeida
"""Mode 1: recover source and destination IPs from a corrupted IPv4 header.

All headers are synthetic (random fields, valid checksum). Corruption is
simulated on those synthetic bytes: random bit flips, a burst error, or erased
bytes (known positions, value lost).

Model = fixed front-end (read the received IP bits; fill a single erased byte
from the checksum syndrome) + a seed-coded MLP that learns the correction.

Model input (196 numbers): the 160 received header bits as +-1 (erased bytes
read 0), a 20-entry erased-byte mask, and the 16-bit checksum syndrome as +-1.
The syndrome is the ones'-complement checksum residual of the received header
and is 0 when the header is intact. Model output: 64 bits (source then
destination).

Baseline: "checksum-guided repair". If the checksum is valid, read the IPs as is.
If exactly one byte is erased, solve for it from the checksum. Otherwise try
every single-bit flip that makes the checksum valid (keeping only headers whose
first byte is 0x45), and take a plurality vote of the IPs those candidates
give, with a seeded random tie-break. It cannot repair bursts or several
flips, so it falls back to reading the bytes as received.
"""
from __future__ import annotations

import numpy as np

from .common import bits_to_ips, ips_to_bits, random_ips

N_BYTES = 20
N_BITS = 160
IN_DIM = N_BITS + N_BYTES + 16
OUT_DIM = 64
SIZES = [IN_DIM, 256, 128, OUT_DIM]

# (kind, level, label). Levels: flip -> bit error rate, burst -> burst length
# in bits, erase -> number of erased bytes.
LEVELS = [
    ("clean", 0, "no corruption"),
    ("flip", 0.001, "bit flips, BER 0.1%"),
    ("flip", 0.003, "bit flips, BER 0.3%"),
    ("flip", 0.01, "bit flips, BER 1%"),
    ("flip", 0.03, "bit flips, BER 3%"),
    ("burst", 4, "burst, 4 bits"),
    ("burst", 8, "burst, 8 bits"),
    ("burst", 16, "burst, 16 bits"),
    ("burst", 32, "burst, 32 bits"),
    ("erase", 1, "1 byte erased"),
    ("erase", 2, "2 bytes erased"),
    ("erase", 3, "3 bytes erased"),
    ("erase", 4, "4 bytes erased"),
]


def _fold(s):
    s = (s & 0xFFFF) + (s >> 16)
    return (s & 0xFFFF) + (s >> 16)


def _words(h):
    h = np.asarray(h)
    return (h[..., 0::2].astype(np.uint32) << 8) | h[..., 1::2].astype(np.uint32)


def syndrome(h) -> np.ndarray:
    """16-bit checksum residual. 0 for an intact header. Works on (..., 20)."""
    return ((~_fold(_words(h).sum(axis=-1))) & 0xFFFF).astype(np.int64)


def build_headers(rng, n, ip_dist="mixed") -> np.ndarray:
    """``(n, 20)`` uint8 synthetic IPv4 headers (no options, valid checksum)."""
    h = np.zeros((n, N_BYTES), np.uint8)
    h[:, 0] = 0x45
    h[:, 1] = rng.choice(np.array([0, 0, 0, 0x10, 0x20, 0xB8], np.uint8), n)
    total = rng.integers(40, 1501, n)
    h[:, 2], h[:, 3] = total >> 8, total & 0xFF
    ident = rng.integers(0, 65536, n)
    h[:, 4], h[:, 5] = ident >> 8, ident & 0xFF
    h[:, 6] = np.where(rng.random(n) < 0.7, 0x40, 0x00)
    h[:, 8] = rng.choice(np.array([64, 64, 128, 255, 63, 57], np.uint8), n)
    h[:, 9] = rng.choice(np.array([6, 6, 17, 1], np.uint8), n)
    src = random_ips(rng, n, ip_dist)
    dst = random_ips(rng, n, ip_dist)
    near = rng.random(n) < 0.4
    dst[near, :3] = src[near, :3]
    h[:, 12:16], h[:, 16:20] = src, dst
    cks = ((~_fold(_words(h).sum(axis=1))) & 0xFFFF).astype(np.int64)
    h[:, 10], h[:, 11] = cks >> 8, cks & 0xFF
    return h


def _arr(v, n, dtype=float):
    return np.broadcast_to(np.asarray(v, dtype), (n,)).copy()


def corrupt(rng, h, kind, level):
    """Return ``(received (n,20) uint8, erased (n,20) bool)``.

    ``level`` may be a scalar or an ``(n,)`` array (BER, burst bits, or erased
    byte count depending on ``kind``).
    """
    n = len(h)
    bits = np.unpackbits(h, axis=1)
    erased = np.zeros((n, N_BYTES), bool)
    if kind == "clean":
        pass
    elif kind == "flip":
        ber = _arr(level, n)
        bits ^= (rng.random((n, N_BITS)) < ber[:, None]).astype(np.uint8)
    elif kind == "burst":
        L = _arr(level, n, int).clip(1, N_BITS)
        start = (rng.random(n) * (N_BITS - L + 1)).astype(int)
        idx = np.arange(N_BITS)[None, :]
        inside = (idx >= start[:, None]) & (idx < (start + L)[:, None])
        edge = (idx == start[:, None]) | (idx == (start + L - 1)[:, None])
        flip = inside & ((rng.random((n, N_BITS)) < 0.5) | edge)
        bits ^= flip.astype(np.uint8)
    elif kind == "erase":
        k = _arr(level, n, int)
        rank = np.argsort(np.argsort(rng.random((n, N_BYTES)), axis=1), axis=1)
        erased = rank < k[:, None]
        bits[np.repeat(erased, 8, axis=1)] = 0
    else:
        raise ValueError(kind)
    return np.packbits(bits, axis=1), erased


def features(recv, erased) -> np.ndarray:
    bits = np.unpackbits(recv, axis=1).astype(np.float32) * 2 - 1
    bits *= ~np.repeat(erased, 8, axis=1)
    s = syndrome(recv)
    sb = ((s[:, None] >> np.arange(15, -1, -1)) & 1).astype(np.float32) * 2 - 1
    return np.concatenate([bits, erased.astype(np.float32), sb], axis=1)


def sample_train(rng, n, ip_dist="mixed"):
    """A mixed batch of every corruption type. Returns ``(X, Y)``."""
    h = build_headers(rng, n, ip_dist)
    kind = rng.choice(4, n, p=[0.10, 0.30, 0.30, 0.30])
    recv = h.copy()
    erased = np.zeros((n, N_BYTES), bool)
    spec = [(1, "flip", lambda m: 10 ** rng.uniform(-3.3, -1.3, m)),
            (2, "burst", lambda m: rng.integers(1, 41, m)),
            (3, "erase", lambda m: rng.integers(1, 6, m))]
    for code, name, lv in spec:
        sel = np.where(kind == code)[0]
        if len(sel):
            recv[sel], erased[sel] = corrupt(rng, h[sel], name, lv(len(sel)))
    return features(recv, erased), ips_to_bits(h[:, 12:20])


def sample_eval(rng, n, kind, level, ip_dist="mixed") -> dict:
    h = build_headers(rng, n, ip_dist)
    recv, erased = corrupt(rng, h, kind, level)
    return {"recv": recv, "erased": erased, "X": features(recv, erased),
            "true": h[:, 12:20].copy()}


def decode(logits) -> np.ndarray:
    return bits_to_ips(np.asarray(logits) > 0)


def raw_read(recv) -> np.ndarray:
    return recv[:, 12:20].copy()


def baseline(recv, erased, seed=0) -> np.ndarray:
    """Checksum-guided repair (see module docstring). Returns ``(n, 8)``."""
    rng = np.random.default_rng(seed)
    out = raw_read(recv)
    s_all = syndrome(recv)
    flips = np.eye(N_BITS, dtype=np.uint8)
    for i in range(len(recv)):
        h, er, s = recv[i], erased[i], int(s_all[i])
        if er.any():
            if er.sum() == 1:
                pos = int(np.argmax(er))
                m = (s >> 8) & 0xFF if pos % 2 == 0 else s & 0xFF
                fixed = h.copy()
                fixed[pos] = m
                out[i] = fixed[12:20]
            continue
        if s == 0:
            continue
        cand = np.unpackbits(h)[None, :] ^ flips
        cand = np.packbits(cand, axis=1)
        ok = (syndrome(cand) == 0) & (cand[:, 0] == 0x45)
        if not ok.any():
            continue
        ips = cand[ok][:, 12:20]
        uniq, counts = np.unique(ips, axis=0, return_counts=True)
        best = np.flatnonzero(counts == counts.max())
        out[i] = uniq[best[rng.integers(0, len(best))]]
    return out


SKIP_GAIN = 4.0


def skip(X) -> np.ndarray:
    """Fixed front-end: read the received IP bits; fill one erased byte.

    Columns 96..159 of the input are the 64 IP bits as +-1 (0 when erased).
    When exactly one header byte is erased, the checksum syndrome equals that
    byte (in its high or low half), so the front-end writes it into the IP bits.
    No stored weights. The seed-coded MLP learns what else to add (priors,
    guesses for several erasures).
    """
    X = np.asarray(X, np.float32)
    out = SKIP_GAIN * X[:, 96:160]
    mask = X[:, N_BITS:N_BITS + N_BYTES]
    one = (mask.sum(axis=1) == 1).astype(np.float32)
    for pos in range(12, 20):
        half = X[:, 180:188] if pos % 2 == 0 else X[:, 188:196]
        lo = (pos - 12) * 8
        out[:, lo:lo + 8] += SKIP_GAIN * (mask[:, pos] * one)[:, None] * half
    return out


def front_end_only(X) -> np.ndarray:
    """What the fixed front-end alone decides (no learning): ``(n, 8)`` octets."""
    return bits_to_ips(skip(X) > 0)
