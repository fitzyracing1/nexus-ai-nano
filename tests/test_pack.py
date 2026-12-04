# Copyright (c) 2026 Joshua Almeida
"""Tests for the compact .sbl1 packer, independent of MNIST."""
from __future__ import annotations

import numpy as np
import pytest
from subbit.codec import SeedCode, encode

from nexus_ai_sub_nano.pack import (
    bit_report,
    dumps_model,
    loads_model,
    pack_ints,
    packed_int_nbytes,
    unpack_ints,
)


@pytest.mark.parametrize("nbits,count", [(1, 7), (4, 9), (12, 40), (12, 1), (16, 3)])
def test_pack_ints_roundtrip(nbits, count):
    rng = np.random.default_rng(0)
    values = rng.integers(0, 2 ** nbits, size=count, dtype=np.int64)
    blob = pack_ints(values, nbits)
    assert len(blob) == packed_int_nbytes(count, nbits)
    got = unpack_ints(blob, nbits, count)
    np.testing.assert_array_equal(got, values)


def test_pack_ints_rejects_overflow():
    with pytest.raises(ValueError):
        pack_ints([16], 4)


def test_sbl1_roundtrip_synthetic():
    rng = np.random.default_rng(1)
    w0 = rng.standard_normal((32, 8)).astype(np.float32)
    w1 = rng.standard_normal((8, 4)).astype(np.float32)
    codes = {
        "W0": encode(w0, block=8, seed_bits=4, scale_bits=4, stages=1, base_seed=7),
        "W1": encode(w1, block=8, seed_bits=4, scale_bits=4, stages=1, base_seed=8),
    }
    others = {"b0": rng.standard_normal(8).astype(np.float32),
              "b1": rng.standard_normal(4).astype(np.float32)}
    blob = dumps_model("toy", [32, 8, 4], codes, others,
                       meta={"base_seed": 7, "ft_steps": 3})
    parsed = loads_model(blob)
    assert parsed["setting"] == "toy"
    assert parsed["sizes"] == [32, 8, 4]
    assert parsed["meta"]["base_seed"] == 7
    assert parsed["meta"]["ft_steps"] == 3
    assert set(parsed["codes"]) == {"W0", "W1"}
    for name, code in codes.items():
        got = parsed["codes"][name]
        assert got.shape == code.shape
        assert got.block == code.block
        assert got.base_seed == code.base_seed
        assert got.searched is True
        np.testing.assert_array_equal(got.idx, code.idx)
        np.testing.assert_array_equal(got.q, code.q)
        np.testing.assert_allclose(got.amax, code.amax)
    for name, val in others.items():
        np.testing.assert_allclose(
            parsed["others"][name], np.asarray(val, np.float16).astype(np.float32)
        )
    # Accounting is exact and independent of the container header.
    report = bit_report(parsed["codes"], parsed["others"])
    assert report["params"] == 32 * 8 + 8 * 4 + 8 + 4
    assert report["stored_bits"] > 0
    assert report["bits_per_weight"] < 32


def test_loads_rejects_bad_magic():
    with pytest.raises(ValueError, match="not an sbl1"):
        loads_model(b"XXXX" + b"\x00" * 16)
