# Copyright (c) 2026 Joshua Almeida
"""Mode 3: read an IP address from a degraded rendered-text image.

Images are rendered in-repo from a built-in 5x7 pixel font (no PIL, so output
is identical everywhere): ``"192.168.001.001"`` style text, every octet padded
to three digits, 15 character cells of 6 pixels, image size 9 x 92. Then:
random contrast and background, Gaussian blur, an optional occluding rectangle,
and Gaussian pixel noise.

Model: a small shared-weight digit reader. It looks at one 9 x 8 patch (one
character cell plus a column of its neighbours) and outputs 10 digit scores:
a fixed template-correlation front-end plus a seed-coded MLP that learns the
correction. It runs on the 12 digit cells. The final read-out picks, for each octet, the
value 0..255 whose three zero-padded digits have the best summed log
probability, so impossible octets such as 999 are never returned.

Baselines: nearest-template matching by normalised cross-correlation on each
digit cell (``baseline``). Its digits are read independently, so it can return
octets above 255, which count as wrong.
"""
from __future__ import annotations

import numpy as np

from .common import random_ips

H, W = 9, 92
CELL = 6
N_CELLS = 15
DIGIT_CELLS = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
PATCH_W = 8
IN_DIM = H * PATCH_W
SIZES = [IN_DIM, 192, 96, 10]

_FONT = {
    "0": [".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."],
    "1": ["..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."],
    "2": [".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"],
    "3": ["#####", "...#.", "..#..", "...#.", "....#", "#...#", ".###."],
    "4": ["...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."],
    "5": ["#####", "#....", "####.", "....#", "....#", "#...#", ".###."],
    "6": ["..##.", ".#...", "#....", "####.", "#...#", "#...#", ".###."],
    "7": ["#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."],
    "8": [".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."],
    "9": [".###.", "#...#", "#...#", ".####", "....#", "...#.", ".##.."],
    ".": [".....", ".....", ".....", ".....", ".....", ".....", "..#.."],
}
GLYPHS = np.array(
    [[[c == "#" for c in row] for row in _FONT[ch]] for ch in "0123456789."],
    np.float32)  # (11, 7, 5)

# digits of every octet value, zero padded: (256, 3)
OCTET_DIGITS = np.array([[v // 100, (v // 10) % 10, v % 10] for v in range(256)])

# name -> (blur sigma, noise sigma, occlusion probability)
LEVELS = [
    ("clean", (0.0, 0.0, 0.0)),
    ("blur 0.5, noise 0.10", (0.5, 0.10, 0.0)),
    ("blur 0.8, noise 0.20", (0.8, 0.20, 0.0)),
    ("blur 1.0, noise 0.30, occlusion", (1.0, 0.30, 1.0)),
    ("blur 1.2, noise 0.40, occlusion", (1.2, 0.40, 1.0)),
]


def ip_digits(ips) -> np.ndarray:
    """``(n, 4)`` octets -> ``(n, 12)`` digits (three per octet)."""
    return OCTET_DIGITS[np.asarray(ips)].reshape(len(ips), 12)


def render(ips) -> np.ndarray:
    """Clean ``(n, 9, 92)`` float32 images of the zero-padded IP text."""
    d = ip_digits(ips).reshape(len(ips), 4, 3)
    chars = np.full((len(ips), N_CELLS), 10)
    for o in range(4):
        chars[:, 4 * o:4 * o + 3] = d[:, o]
    img = np.zeros((len(ips), H, W), np.float32)
    for c in range(N_CELLS):
        x0 = 1 + CELL * c
        img[:, 1:8, x0:x0 + 5] = GLYPHS[chars[:, c]]
    return img


def _kernel(sigma):
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def _blur(img, sigma):
    k, r = _kernel(sigma)
    out = np.zeros_like(img)
    p = np.pad(img, ((0, 0), (0, 0), (r, r)), mode="edge")
    for i, w in enumerate(k):
        out += w * p[:, :, i:i + img.shape[2]]
    p = np.pad(out, ((0, 0), (r, r), (0, 0)), mode="edge")
    out2 = np.zeros_like(img)
    for i, w in enumerate(k):
        out2 += w * p[:, i:i + img.shape[1], :]
    return out2


def degrade(rng, img, blur, noise, occlude):
    """Apply contrast/background, blur, occlusion and noise. Params: scalars or (n,)."""
    n = len(img)
    blur = np.broadcast_to(np.asarray(blur, float), (n,))
    noise = np.broadcast_to(np.asarray(noise, float), (n,))
    occlude = np.broadcast_to(np.asarray(occlude, float), (n,))
    contrast = rng.uniform(0.7, 1.0, n).astype(np.float32)
    bg = rng.uniform(0.0, 0.15, n).astype(np.float32)
    out = img * contrast[:, None, None] + bg[:, None, None]
    for s in np.unique(blur):
        if s > 0:
            sel = blur == s
            out[sel] = _blur(out[sel], float(s))
    w = rng.integers(4, 11, n)
    h = rng.integers(3, 8, n)
    x0 = (rng.random(n) * (W - w + 1)).astype(int)
    y0 = (rng.random(n) * (H - h + 1)).astype(int)
    xs, ys = np.arange(W)[None, :], np.arange(H)[None, :]
    mx = (xs >= x0[:, None]) & (xs < (x0 + w)[:, None])
    my = (ys >= y0[:, None]) & (ys < (y0 + h)[:, None])
    box = my[:, :, None] & mx[:, None, :] & (rng.random(n) < occlude)[:, None, None]
    out = np.where(box, rng.uniform(0, 1, n).astype(np.float32)[:, None, None], out)
    out = out + (noise[:, None, None] * rng.standard_normal(out.shape)).astype(np.float32)
    return out.astype(np.float32)


def patches(img) -> np.ndarray:
    """``(n, 9, 92)`` -> ``(n, 12, 72)`` flattened per-cell patches."""
    cols = [img[:, :, CELL * c:CELL * c + PATCH_W].reshape(len(img), -1)
            for c in DIGIT_CELLS]
    return np.stack(cols, axis=1)


def sample_train(rng, n_images, ip_dist="mixed"):
    """Random degradation per image. Returns ``(X (n*12, 72), y (n*12,))``."""
    ips = random_ips(rng, n_images, ip_dist)
    blur = rng.choice(np.array([0.0, 0.5, 0.8, 1.0, 1.2]), n_images)
    noise = rng.uniform(0.0, 0.45, n_images)
    occ = (rng.random(n_images) < 0.4).astype(float)
    img = degrade(rng, render(ips), blur, noise, occ)
    X = patches(img).reshape(-1, IN_DIM)
    return X, ip_digits(ips).reshape(-1)


def sample_eval(rng, n, level, ip_dist="mixed") -> dict:
    blur, noise, occ = dict(LEVELS)[level]
    ips = random_ips(rng, n, ip_dist)
    img = degrade(rng, render(ips), blur, noise, occ)
    return {"img": img, "X": patches(img).reshape(-1, IN_DIM), "true": ips}


def _tokens(digits) -> np.ndarray:
    d = digits.reshape(len(digits), 4, 3)
    return d[:, :, 0] * 100 + d[:, :, 1] * 10 + d[:, :, 2]


def decode(logits, n=None) -> np.ndarray:
    """``(n*12, 10)`` scores -> ``(n, 4)`` octets with the octet<=255 read-out."""
    lg = np.asarray(logits, np.float64)
    lg = lg - lg.max(axis=1, keepdims=True)
    lp = (lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))).reshape(-1, 4, 3, 10)
    score = sum(lp[:, :, j, :][:, :, OCTET_DIGITS[:, j]] for j in range(3))  # (n,4,256)
    return score.argmax(axis=2).astype(np.uint8)


def argmax_tokens(logits) -> np.ndarray:
    """Digit-wise argmax, as ``(n, 4)`` octet tokens (can exceed 255)."""
    return _tokens(np.asarray(logits).argmax(axis=1).reshape(-1, 12))


_TEMPLATES = GLYPHS[:10].reshape(10, -1)
_TEMPLATES = (_TEMPLATES - _TEMPLATES.mean(1, keepdims=True))
_TEMPLATES = _TEMPLATES / np.linalg.norm(_TEMPLATES, axis=1, keepdims=True)


def baseline(img) -> np.ndarray:
    """Nearest-template (normalised correlation) reading. ``(n, 4)`` tokens."""
    p = patches(img).reshape(len(img), 12, H, PATCH_W)[:, :, 1:8, 1:6].reshape(-1, 35)
    p = p - p.mean(axis=1, keepdims=True)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-6)
    digits = (p @ _TEMPLATES.T).argmax(axis=1).reshape(-1, 12)
    return _tokens(digits)


SKIP_GAIN = 8.0


def skip(X) -> np.ndarray:
    """Fixed front-end: normalised correlation with the ten clean digit templates.

    ``X`` is ``(m, 72)`` patches. The seed-coded MLP learns a correction on top.
    """
    p = np.asarray(X).reshape(len(X), H, PATCH_W)[:, 1:8, 1:6].reshape(len(X), 35)
    p = p - p.mean(axis=1, keepdims=True)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-6)
    return (SKIP_GAIN * (p @ _TEMPLATES.T)).astype(np.float32)
