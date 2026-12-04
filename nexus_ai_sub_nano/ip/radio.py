# Copyright (c) 2026 Joshua Almeida
"""Mode 2: recover an IPv4 address from simulated noisy, jammed symbols.

Link model (all simulated, nothing is received from a real radio):

* The 32 IP bits are sent three times in a row (rate-1/3 block repetition),
  giving 96 coded bits.
* BPSK: one coded bit per real symbol, +-1. QPSK: two coded bits per complex
  symbol, I and Q each +-1 (48 symbols). Per real dimension the signal
  amplitude is 1.
* Channel: AWGN with ``SNR = 10 log10(1 / sigma^2)`` dB per real dimension,
  plus optional simulated interference:
  - narrowband: a sinusoid of amplitude ``a`` (a real tone for BPSK, a complex
    tone for QPSK) with random frequency and phase;
  - burst: extra Gaussian noise of standard deviation ``std`` over a random
    window covering a fraction of the frame.

Model = fixed front-end (impulse blanking, then soft-decision combining of the
three copies) plus a seed-coded MLP that learns corrections. Model input: the 96 received real
values plus a QPSK flag (97 numbers). Output: 32 bits.

Baseline: hard-decision demodulation (sign of every real value) followed by a
majority vote over the three copies. ``front_end_only`` (the model's fixed
front-end with the learned MLP removed) is reported as an ablation, so the gain
that comes from learning is visible separately from the gain of the front-end.
"""
from __future__ import annotations

import numpy as np

from .common import bits_to_ips, ips_to_bits, random_ips

REPS = 3
N_IP_BITS = 32
N_REAL = REPS * N_IP_BITS
IN_DIM = N_REAL + 1
OUT_DIM = N_IP_BITS
SIZES = [IN_DIM, 192, 96, OUT_DIM]

# (label, kwargs for simulate()). SNR in dB per real dimension.
LEVELS = [
    ("AWGN 0 dB", dict(snr_db=0.0)),
    ("AWGN 3 dB", dict(snr_db=3.0)),
    ("AWGN 6 dB", dict(snr_db=6.0)),
    ("AWGN 9 dB", dict(snr_db=9.0)),
    ("6 dB + tone jammer a=0.8", dict(snr_db=6.0, nb_amp=0.8)),
    ("6 dB + tone jammer a=1.2", dict(snr_db=6.0, nb_amp=1.2)),
    ("6 dB + tone jammer a=1.6", dict(snr_db=6.0, nb_amp=1.6)),
    ("6 dB + burst 6% of frame", dict(snr_db=6.0, burst_frac=0.06, burst_std=3.0)),
    ("6 dB + burst 12% of frame", dict(snr_db=6.0, burst_frac=0.12, burst_std=3.0)),
    ("6 dB + burst 25% of frame", dict(snr_db=6.0, burst_frac=0.25, burst_std=3.0)),
]


def _arr(v, n, dtype=float):
    return np.broadcast_to(np.asarray(v, dtype), (n,)).copy()


def simulate(rng, ip_bits, is_qpsk, snr_db, nb_amp=0.0, burst_frac=0.0,
             burst_std=3.0):
    """Send ``(n, 32)`` bits through the simulated channel. Returns ``(n, 96)``.

    Every parameter may be a scalar or an ``(n,)`` array.
    """
    n = len(ip_bits)
    q = _arr(is_qpsk, n, bool)
    snr = _arr(snr_db, n)
    amp = _arr(nb_amp, n)
    bf = _arr(burst_frac, n)
    bstd = _arr(burst_std, n)
    x = 2.0 * np.tile(np.asarray(ip_bits, np.float32), (1, REPS)) - 1.0
    y = x + (10.0 ** (-snr / 20.0))[:, None] * rng.standard_normal(x.shape)
    k = np.arange(N_REAL)[None, :]
    # Narrowband tone, indexed by symbol time (QPSK uses two reals per symbol).
    f = rng.uniform(0.03, 0.45, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    t = np.where(q[:, None], k // 2, k)
    phase = 2 * np.pi * f[:, None] * t + phi[:, None]
    tone = np.where(q[:, None] & (k % 2 == 1), np.sin(phase), np.cos(phase))
    y += amp[:, None] * tone
    # Burst: a window of symbols gets extra noise.
    nsym = np.where(q, N_REAL // 2, N_REAL)
    scale = np.where(q, 2, 1)
    L = np.where(bf > 0, np.maximum(1, np.round(bf * nsym)), 0).astype(int)
    start = (rng.random(n) * (nsym - L + 1)).astype(int) * scale
    inside = (k >= start[:, None]) & (k < (start + L * scale)[:, None]) & (L > 0)[:, None]
    y += inside * bstd[:, None] * rng.standard_normal(x.shape)
    return y.astype(np.float32)


def features(y, is_qpsk) -> np.ndarray:
    return np.concatenate([y, np.asarray(is_qpsk, np.float32)[:, None]], axis=1)


def sample_train(rng, n, ip_dist="mixed"):
    ips = random_ips(rng, n, ip_dist)
    q = rng.random(n) < 0.5
    snr = rng.uniform(-1.0, 10.0, n)
    kind = rng.choice(3, n, p=[0.25, 0.35, 0.40])
    amp = np.where(kind == 1, rng.uniform(0.3, 1.9, n), 0.0)
    bf = np.where(kind == 2, rng.uniform(0.03, 0.30, n), 0.0)
    bstd = rng.uniform(2.0, 5.0, n)
    y = simulate(rng, ips_to_bits(ips), q, snr, amp, bf, bstd)
    return features(y, q), ips_to_bits(ips)


def sample_eval(rng, n, is_qpsk, ip_dist="mixed", **channel) -> dict:
    ips = random_ips(rng, n, ip_dist)
    q = np.full(n, bool(is_qpsk))
    y = simulate(rng, ips_to_bits(ips), q, **channel)
    return {"y": y, "X": features(y, q), "true": ips}


def decode(logits) -> np.ndarray:
    return bits_to_ips(np.asarray(logits) > 0)


def baseline(y) -> np.ndarray:
    """Hard-decision demod + majority vote over the 3 copies. ``(n, 4)``."""
    hard = (np.asarray(y) > 0).reshape(len(y), REPS, N_IP_BITS)
    return bits_to_ips(hard.sum(axis=1) * 2 > REPS)


SKIP_GAIN = 1.5
BLANK_WINDOW = 9
BLANK_THRESHOLD = 4.5


def _local_energy(y, w=BLANK_WINDOW):
    """Mean of ``y**2`` over a centred window of ``w`` values (edge padded)."""
    pad = w // 2
    yp = np.pad(np.asarray(y, np.float64) ** 2, ((0, 0), (pad, pad)), mode="edge")
    cs = np.cumsum(np.pad(yp, ((0, 0), (1, 0))), axis=1)
    return ((cs[:, w:] - cs[:, :-w]) / w).astype(np.float32)


def skip(X) -> np.ndarray:
    """Fixed front-end: impulse blanking, then soft-decision combining.

    Values whose local energy (a 9-value window of squared amplitude) exceeds
    4.5 are zeroed, which removes most burst-jammed symbols; the three copies
    of every IP bit are then added. No stored weights. The seed-coded MLP
    learns corrections on top.
    """
    y = np.asarray(X, np.float32)[:, :N_REAL]
    z = np.where(_local_energy(y) <= BLANK_THRESHOLD, y, 0.0)
    return SKIP_GAIN * z.reshape(len(y), REPS, N_IP_BITS).sum(axis=1)


def front_end_only(y) -> np.ndarray:
    """What the fixed front-end alone decides (no learning): ``(n, 4)`` octets."""
    return bits_to_ips(skip(y) > 0)
