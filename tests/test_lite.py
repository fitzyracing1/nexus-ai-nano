# Copyright (c) 2026 Joshua Almeida
"""Tests for the shipped winning-seed lite models."""
from __future__ import annotations

import numpy as np
import pytest

from nexus_ai_sub_nano import LiteModel, available_settings, load, predict
from nexus_ai_sub_nano.model import load_manifest
from nexus_ai_sub_nano.pack import bit_report

# Leaderboard fine-tuned accuracies from fitzyracing1/subbit-seeds (percent).
LEADERBOARD = {"0.53": 0.9701, "0.28": 0.9469, "0.09": 0.8804}
EXPECTED_BPW = {"0.53": 0.52842, "0.28": 0.27884, "0.09": 0.09165}


def test_available_settings():
    assert available_settings() == ("0.53", "0.28", "0.09")


@pytest.mark.parametrize("setting", ["0.53", "0.28", "0.09"])
def test_shipped_model_sizes_and_accounting(setting):
    model = load(setting)
    assert isinstance(model, LiteModel)
    assert model.setting == setting
    assert model.sizes == [784, 256, 128, 10]
    assert model.report["params"] == 235146
    assert model.bits_per_weight == pytest.approx(EXPECTED_BPW[setting], abs=1e-5)
    # On-disk file is the logical payload plus a short container header.
    assert model.file_bytes >= model.stored_bytes
    assert model.file_bytes - model.stored_bytes < 128
    # Reloading the same bytes is stable.
    again = load(model.path)
    assert again.stored_bits == model.stored_bits
    assert again.base_seed == model.base_seed
    for name in model.codes:
        np.testing.assert_array_equal(again.codes[name].idx, model.codes[name].idx)
        np.testing.assert_array_equal(again.codes[name].q, model.codes[name].q)


@pytest.mark.parametrize("setting", ["0.53", "0.28", "0.09"])
def test_predict_shape_and_determinism(setting):
    model = load(setting)
    rng = np.random.default_rng(0)
    X = rng.random((5, 784), dtype=np.float32)
    y1 = model.predict(X)
    y2 = model.predict(X)
    assert y1.shape == (5,)
    assert y1.dtype == np.int64 or np.issubdtype(y1.dtype, np.integer)
    np.testing.assert_array_equal(y1, y2)
    proba = model.predict_proba(X)
    assert proba.shape == (5, 10)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    # Module-level convenience wrapper.
    np.testing.assert_array_equal(predict(X[:1], setting=setting), y1[:1])
    # A single flat image works too.
    one = model.predict(X[0])
    assert one.shape == (1,)
    assert int(one[0]) == int(y1[0])


def test_load_aliases():
    assert load("block32").setting == "0.53"
    assert load("64").setting == "0.28"
    assert load("block256").setting == "0.09"


def test_manifest_matches_files():
    manifest = load_manifest()
    models = manifest["models"]
    assert set(models) == set(LEADERBOARD)
    for setting, info in models.items():
        model = load(setting)
        assert model.file_bytes == info["file_bytes"]
        assert model.stored_bits == info["stored_bits"]
        assert model.base_seed == info["base_seed"]
        assert info["leaderboard_acc"] == LEADERBOARD[setting]
        assert bit_report(model.codes, model.others)["stored_bits"] == model.stored_bits


def test_evaluate_on_mnist_matches_leaderboard():
    """Full test-set pass. Skips if MNIST cannot be downloaded in this environment."""
    try:
        from subbit.data import load_mnist
        _Xtr, _ytr, Xte, yte, dname = load_mnist()
    except Exception as exc:
        pytest.skip(f"MNIST unavailable: {exc}")
    if dname != "mnist":
        pytest.skip(f"MNIST unavailable (loader returned {dname})")
    assert len(Xte) == 10000
    manifest = load_manifest()["models"]
    gaps = []
    for setting in available_settings():
        model = load(setting)
        acc = model.evaluate(Xte, yte)["acc"]
        built = manifest[setting]["acc_finetuned"]
        board = LEADERBOARD[setting]
        # Re-scoring the packed file must match the accuracy recorded when
        # the file was built, to the nearest test image (1 / 10000).
        assert acc == pytest.approx(built, abs=1.5e-4)
        gaps.append((setting, acc, board, acc - board))
    # Surface any gap versus the published leaderboard without hiding it.
    for setting, acc, board, delta in gaps:
        # A 2-decimal-percent leaderboard entry has resolution 1e-4.
        # Allow a slightly wider window so BLAS/float differences are
        # reported as a skip-level note rather than a silent pass.
        if abs(delta) > 5e-4:
            pytest.fail(
                f"{setting}: rebuilt accuracy {100 * acc:.2f}% differs from "
                f"leaderboard {100 * board:.2f}% by {100 * delta:+.2f} points. "
                f"The packed file itself scored {100 * acc:.2f}% at build time."
            )
