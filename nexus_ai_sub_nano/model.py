# Copyright (c) 2026 Joshua Almeida
"""Load a packed subbit model, rebuild its weights, and run inference."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from subbit.codec import decode

from .pack import bit_report, loads_model

MODELS_PACKAGE = "nexus_ai_sub_nano.models"
SETTINGS = ("0.53", "0.28", "0.09")


def _models_dir() -> Path:
    return Path(__file__).resolve().parent / "models"


def available_settings() -> tuple[str, ...]:
    """Settings that ship with the package, in bits-per-weight label order."""
    return SETTINGS


def setting_path(setting: str) -> Path:
    setting = _normalize_setting(setting)
    path = _models_dir() / f"{setting}.sbl1"
    if not path.is_file():
        raise FileNotFoundError(
            f"no packed model for setting {setting!r} at {path}"
        )
    return path


def _normalize_setting(setting: str) -> str:
    setting = str(setting).strip()
    aliases = {
        "0.53": "0.53", "53": "0.53", "block32": "0.53", "32": "0.53",
        "0.28": "0.28", "28": "0.28", "block64": "0.28", "64": "0.28",
        "0.09": "0.09", "09": "0.09", "0.092": "0.09", "block256": "0.09",
        "256": "0.09",
    }
    if setting in aliases:
        return aliases[setting]
    # Allow a filesystem path to a .sbl1 file through load().
    return setting


def load_manifest() -> dict:
    path = _models_dir() / "manifest.json"
    if not path.is_file():
        return {"models": {}}
    return json.loads(path.read_text())


@dataclass
class LiteModel:
    """A seed-coded MLP whose weights are rebuilt from a packed ``.sbl1`` file."""

    setting: str
    sizes: list
    codes: dict
    others: dict
    params: dict = field(repr=False)
    meta: dict = field(default_factory=dict)
    path: Path | None = None
    report: dict = field(default_factory=dict)
    file_bytes: int = 0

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
    def base_seed(self) -> int:
        return int(self.meta.get("base_seed", 0))

    @property
    def block(self) -> int:
        return int(self.meta.get("block", next(iter(self.codes.values())).block))

    def _prepare(self, X) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"expected a 1-d or 2-d array of pixels, got shape {X.shape}")
        expect = int(self.sizes[0])
        if X.shape[1] != expect:
            raise ValueError(f"expected {expect} features, got {X.shape[1]}")
        if np.issubdtype(X.dtype, np.integer) or (X.size and float(np.nanmax(X)) > 1.5):
            X = X.astype(np.float32) / 255.0
        else:
            X = X.astype(np.float32)
        return X

    def logits(self, X) -> np.ndarray:
        """Return unnormalized class scores, shape (N, n_classes)."""
        h = self._prepare(X)
        L = len(self.sizes) - 1
        p = self.params
        for i in range(L):
            h = h @ p[f"W{i}"] + p[f"b{i}"]
            if i < L - 1:
                h = np.maximum(h, 0)
        return h

    def predict_proba(self, X) -> np.ndarray:
        """Return softmax probabilities, shape (N, n_classes)."""
        lg = self.logits(X)
        z = lg - lg.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return p

    def predict(self, X) -> np.ndarray:
        """Return predicted class indices, shape (N,)."""
        return self.logits(X).argmax(axis=1)

    def evaluate(self, X, y, batch: int = 4096) -> dict:
        """Score accuracy and mean softmax cross-entropy on a labeled set."""
        X = self._prepare(X)
        y = np.asarray(y)
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        correct, loss = 0, 0.0
        for s in range(0, len(X), batch):
            lg = self.logits(X[s:s + batch])
            yy = y[s:s + batch]
            z = lg.astype(np.float64)
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            loss += -np.log(p[np.arange(len(yy)), yy] + 1e-12).sum()
            correct += int((lg.argmax(1) == yy).sum())
        n = len(X)
        return {"acc": correct / n, "loss": float(loss / n), "correct": correct, "n": n}


def load(setting_or_path: str | Path) -> LiteModel:
    """Load a shipped setting (``0.53``, ``0.28``, ``0.09``) or a ``.sbl1`` path."""
    raw = str(setting_or_path)
    path = Path(raw)
    if path.suffix == ".sbl1" or path.is_file():
        data = path.read_bytes()
        source = path
        setting_hint = path.stem
    else:
        source = setting_path(raw)
        data = source.read_bytes()
        setting_hint = _normalize_setting(raw)
    parsed = loads_model(data)
    codes = parsed["codes"]
    others = parsed["others"]
    params = dict(others)
    for name, code in codes.items():
        params[name] = decode(code)
    report = bit_report(codes, others)
    setting = parsed["setting"] or setting_hint
    return LiteModel(
        setting=setting,
        sizes=list(parsed["sizes"]),
        codes=codes,
        others=others,
        params=params,
        meta=parsed["meta"],
        path=source,
        report=report,
        file_bytes=len(data),
    )


def predict(X, setting: str = "0.53") -> np.ndarray:
    """Predict class indices with a shipped model. Convenience around ``load``."""
    return load(setting).predict(X)
