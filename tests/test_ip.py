# Copyright (c) 2026 Joshua Almeida
"""Tests for the IP-recovery modes. All data is synthetic and generated here."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nexus_ai_sub_nano import cli
from nexus_ai_sub_nano.ip import (MODES, evaluate_mode, format_table, load_task_model,
                                  score_ips)
from nexus_ai_sub_nano.ip import header as H
from nexus_ai_sub_nano.ip import image as I
from nexus_ai_sub_nano.ip import radio as R
from nexus_ai_sub_nano.ip import train as T
from nexus_ai_sub_nano.ip.common import bits_to_ips, ips_to_bits, random_ips
from nexus_ai_sub_nano.ip.net import MODELS_DIR
from nexus_ai_sub_nano.pack import loads_model


def rng(seed=0):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- common
def test_random_ips_and_bits_roundtrip():
    for dist in ("mixed", "uniform"):
        ips = random_ips(rng(), 500, dist)
        assert ips.shape == (500, 4) and ips.dtype == np.uint8
        np.testing.assert_array_equal(bits_to_ips(ips_to_bits(ips)), ips)
    mixed = random_ips(rng(1), 4000, "mixed")
    private = ((mixed[:, 0] == 10) | (mixed[:, 0] == 192) | (mixed[:, 0] == 172)).mean()
    assert private > 0.15  # structured half exists
    with pytest.raises(ValueError):
        random_ips(rng(), 3, "nope")


def test_score_ips_counts_each_ip():
    true = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], np.uint8)
    pred = np.array([[1, 2, 3, 4, 5, 6, 7, 9]], np.uint8)
    s = score_ips(pred, true)
    assert s["exact"] == 0.5 and s["octet"] == 7 / 8


# ---------------------------------------------------------------- header
def test_header_checksum_valid_and_syndrome_detects_flip():
    h = H.build_headers(rng(), 300)
    assert (H.syndrome(h) == 0).all()
    assert (h[:, 0] == 0x45).all()
    bad = h.copy()
    bad[:, 14] ^= 0x01  # flip one bit in the source IP
    assert (H.syndrome(bad) != 0).all()


@pytest.mark.parametrize("kind,level", [("flip", 0.02), ("burst", 16), ("erase", 3)])
def test_header_corruption_changes_bytes(kind, level):
    h = H.build_headers(rng(), 200)
    recv, erased = H.corrupt(rng(1), h, kind, level)
    assert recv.shape == h.shape and erased.shape == h.shape
    assert (recv != h).any(axis=1).mean() > 0.5
    if kind == "erase":
        assert (erased.sum(axis=1) == 3).all()
        assert (recv[erased] == 0).all()
    else:
        assert not erased.any()


def test_header_one_erased_byte_is_solved_by_checksum():
    d = H.sample_eval(rng(2), 400, "erase", 1)
    raw = score_ips(H.raw_read(d["recv"]), d["true"])["exact"]
    assert raw < 1.0
    assert score_ips(H.baseline(d["recv"], d["erased"]), d["true"])["exact"] == 1.0
    assert score_ips(H.front_end_only(d["X"]), d["true"])["exact"] == 1.0


def test_header_baseline_passes_clean_headers():
    d = H.sample_eval(rng(3), 200, "clean", 0)
    assert score_ips(H.baseline(d["recv"], d["erased"]), d["true"])["exact"] == 1.0


def test_header_features_shape():
    X, Y = H.sample_train(rng(4), 64)
    assert X.shape == (64, H.IN_DIM) and Y.shape == (64, H.OUT_DIM)
    assert set(np.unique(Y)) <= {0.0, 1.0}


# ----------------------------------------------------------------- radio
def test_radio_shapes_and_modulation_flag():
    ips = random_ips(rng(), 50)
    for q in (False, True):
        y = R.simulate(rng(1), ips_to_bits(ips), np.full(50, q), snr_db=6.0)
        assert y.shape == (50, R.N_REAL)
    d = R.sample_eval(rng(2), 20, True, snr_db=6.0)
    assert d["X"].shape == (20, R.IN_DIM) and (d["X"][:, -1] == 1).all()
    X, Y = R.sample_train(rng(3), 40)
    assert X.shape == (40, R.IN_DIM) and Y.shape == (40, R.OUT_DIM)


def test_radio_clean_channel_is_decoded_exactly():
    for q in (False, True):
        d = R.sample_eval(rng(5), 200, q, snr_db=30.0)
        assert score_ips(R.baseline(d["y"]), d["true"])["exact"] == 1.0
        assert score_ips(R.front_end_only(d["X"]), d["true"])["exact"] == 1.0


def test_radio_burst_hurts_hard_decisions_more_than_it_should_be_free():
    clean = R.sample_eval(rng(6), 300, False, snr_db=6.0)
    jam = R.sample_eval(rng(6), 300, False, snr_db=6.0, burst_frac=0.25, burst_std=3.0)
    assert (score_ips(R.baseline(jam["y"]), jam["true"])["exact"]
            < score_ips(R.baseline(clean["y"]), clean["true"])["exact"])


def test_radio_blanking_helps_against_bursts():
    d = R.sample_eval(rng(7), 600, False, snr_db=6.0, burst_frac=0.25, burst_std=3.0)
    plain = bits_to_ips(d["y"].reshape(-1, R.REPS, R.N_IP_BITS).sum(axis=1) > 0)
    assert (score_ips(R.front_end_only(d["X"]), d["true"])["exact"]
            > score_ips(plain, d["true"])["exact"])


# ----------------------------------------------------------------- image
def test_image_render_is_deterministic_and_shaped():
    ips = np.array([[192, 168, 1, 7], [10, 0, 0, 255]], np.uint8)
    a, b = I.render(ips), I.render(ips)
    assert a.shape == (2, I.H, I.W)
    np.testing.assert_array_equal(a, b)
    assert a.min() == 0.0 and a.max() == 1.0
    assert I.patches(a).shape == (2, 12, I.IN_DIM)


def test_image_template_baseline_reads_clean_images():
    d = I.sample_eval(rng(8), 200, "clean")
    assert score_ips(I.baseline(d["img"]), d["true"])["exact"] == 1.0


def test_image_octet_readout_never_exceeds_255():
    lg = np.zeros((12, 10))
    lg[:, 9] = 50.0  # every cell says "9" -> 999, which is not an octet
    out = I.decode(lg)
    assert out.shape == (1, 4) and (out <= 255).all()
    lg = np.zeros((12, 10))
    for cell, digit in enumerate([2, 5, 5] * 4):
        lg[cell, digit] = 50.0
    assert I.decode(lg).tolist() == [[255, 255, 255, 255]]


def test_image_degradation_changes_pixels():
    ips = random_ips(rng(9), 20)
    clean = I.render(ips)
    out = I.degrade(rng(10), clean, 1.0, 0.3, 1.0)
    assert out.shape == clean.shape and np.abs(out - clean).mean() > 0.05


# ---------------------------------------------------------- shipped models
@pytest.mark.parametrize("mode", MODES)
def test_shipped_models_match_manifest(mode):
    manifest = json.loads((MODELS_DIR / "manifest.json").read_text())["models"][mode]
    net = load_task_model(mode)
    assert net.setting == mode
    assert net.file_bytes == manifest["file_bytes"] == (MODELS_DIR / f"{mode}.sbl1").stat().st_size
    assert net.stored_bits == manifest["stored_bits"]
    assert net.n_params == manifest["params"]
    assert net.sizes == manifest["architecture"]
    assert net.file_bytes < 20_000  # tiny
    assert net.stored_bytes <= net.file_bytes
    assert 0 < net.bits_per_weight < 4
    loads_model((MODELS_DIR / f"{mode}.sbl1").read_bytes())  # parses cleanly


def _row(res, cond):
    return next(r for r in res["rows"] if r["condition"] == cond)


def test_header_model_small_eval():
    res = evaluate_mode("header", n=200, seed=1)
    assert _row(res, "no corruption")["model"]["exact"] >= 0.99
    assert _row(res, "1 byte erased")["model"]["exact"] >= 0.98
    # With several erased bytes the learned priors should not lose to a raw read.
    worse = sum(_row(res, c)["model"]["exact"] + 0.06 < _row(res, c)["raw"]["exact"]
                for _, _, c in H.LEVELS)
    assert worse == 0
    assert len(res["rows"]) == len(H.LEVELS)


def test_radio_model_small_eval():
    res = evaluate_mode("radio", n=200, seed=1)
    assert len(res["rows"]) == 2 * len(R.LEVELS)
    for g in ("BPSK", "QPSK"):
        rows = [r for r in res["rows"] if r["group"] == g]
        by = {r["condition"]: r for r in rows}
        assert by["AWGN 9 dB"]["model"]["exact"] >= 0.95
        # The soft/blanking front-end plus learning should beat hard decisions at 3 dB.
        assert by["AWGN 3 dB"]["model"]["exact"] > by["AWGN 3 dB"]["baseline"]["exact"]


def test_image_model_small_eval():
    res = evaluate_mode("image", n=200, seed=1)
    assert _row(res, "clean")["model"]["exact"] >= 0.98
    assert _row(res, "blur 0.5, noise 0.10")["model"]["exact"] >= 0.95
    mid = _row(res, "blur 0.8, noise 0.20")
    assert mid["model"]["exact"] > mid["baseline"]["exact"]


def test_evaluation_is_deterministic():
    a = evaluate_mode("image", n=60, seed=3)
    b = evaluate_mode("image", n=60, seed=3)
    assert a["rows"] == b["rows"]


def test_format_table_text_and_markdown():
    res = evaluate_mode("image", n=40, seed=0)
    text = format_table(res)
    assert "model size:" in text and "bits/weight" in text and "clean" in text
    md = format_table(res, markdown=True)
    assert md.count("|---") >= 1 and "| condition |" in md


# ------------------------------------------------------------------- CLI
@pytest.mark.parametrize("mode", MODES)
def test_cli_ip_runs(mode, capsys, tmp_path):
    out_json = tmp_path / "r.json"
    out_md = tmp_path / "r.md"
    rc = cli.main(["ip", "--mode", mode, "-n", "30", "--json", str(out_json),
                   "--markdown", str(out_md)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "bits/weight" in text and "bytes" in text
    data = json.loads(out_json.read_text())
    assert data[0]["mode"] == mode and data[0]["rows"]
    assert out_md.read_text().startswith(f"### {mode}")


@pytest.mark.parametrize("mode", MODES)
def test_cli_ip_demo(mode, capsys):
    assert cli.main(["ip", "--mode", mode, "--demo"]) == 0
    assert "true" in capsys.readouterr().out


def test_cli_ip_uniform_dist(capsys):
    assert cli.main(["ip", "--mode", "image", "-n", "20", "--ip-dist", "uniform"]) == 0
    assert "uniform IPs" in capsys.readouterr().out


# -------------------------------------------------------------- training
def test_training_smoke(monkeypatch):
    """Train, seed-search, fine-tune and pack a tiny model end to end."""
    for mode in ("header", "radio", "image"):
        cfg = dict(T.CONFIG[mode])
        cfg.update(val_n=60 if mode != "image" else 20, pool_n=300 if mode != "image" else 30,
                   blocks=(32,))
        monkeypatch.setitem(T.CONFIG, mode, cfg)
        blob, entry = T.build_mode(mode, n_seeds=1, steps=20, ft_steps=5, block=32,
                                   log=lambda *a: None)
        parsed = loads_model(blob)
        assert parsed["setting"] == mode and parsed["sizes"] == cfg["mod"].SIZES
        assert entry["file_bytes"] == len(blob)
        assert entry["bits_per_weight"] > 0
