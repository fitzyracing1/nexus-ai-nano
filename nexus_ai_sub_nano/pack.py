# Copyright (c) 2026 Joshua Almeida
"""Compact binary format for a subbit-encoded model (seeds, scales, biases).

The logical stored-bit count matches ``subbit.nn.bit_report``: each weight
matrix pays for a 64-bit base seed, one fp32 scale range per stage, 32 bits
per shape dimension, 32 bits of (block, seed_bits, scale_bits, stages), and
``stages * nblocks * (seed_bits + scale_bits)`` payload bits. Biases are
stored as IEEE fp16 (16 bits each). The on-disk ``.sbl1`` file adds a short
container header (magic, version, architecture, setting name) on top of that.
"""
from __future__ import annotations

import io
import struct
from typing import BinaryIO

import numpy as np
from subbit.codec import SeedCode, dequantize_alpha

MAGIC = b"SBL1"
VERSION = 1
OTHER_PARAM_BITS = 16
# Same header accounting as subbit.codec.SeedCode.header_bits.
_BASE_SEED_BITS = 64

_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_U64 = struct.Struct("<Q")
_F32 = struct.Struct("<f")


def pack_ints(values, nbits: int) -> bytes:
    """Pack non-negative integers into a little-endian bit stream."""
    arr = np.asarray(values, dtype=np.uint64).reshape(-1)
    if nbits < 0:
        raise ValueError("nbits must be >= 0")
    if nbits == 0:
        return b""
    limit = 1 << nbits
    if arr.size and int(arr.max()) >= limit:
        raise ValueError(f"value {int(arr.max())} does not fit in {nbits} bits")
    out = bytearray()
    acc = 0
    fill = 0
    for v in arr.tolist():
        acc |= int(v) << fill
        fill += nbits
        while fill >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            fill -= 8
    if fill:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack_ints(data: bytes, nbits: int, count: int) -> np.ndarray:
    """Inverse of ``pack_ints``."""
    if nbits < 0:
        raise ValueError("nbits must be >= 0")
    if count < 0:
        raise ValueError("count must be >= 0")
    if nbits == 0:
        return np.zeros(count, dtype=np.int64)
    need = (count * nbits + 7) // 8
    if len(data) < need:
        raise ValueError(f"need {need} packed bytes, got {len(data)}")
    out = np.empty(count, dtype=np.int64)
    mask = (1 << nbits) - 1
    acc = 0
    fill = 0
    i = 0
    pos = 0
    while i < count:
        while fill < nbits:
            acc |= data[pos] << fill
            fill += 8
            pos += 1
        out[i] = acc & mask
        acc >>= nbits
        fill -= nbits
        i += 1
    return out


def packed_int_nbytes(count: int, nbits: int) -> int:
    return (count * nbits + 7) // 8 if nbits > 0 else 0


def header_bits(shape, stages: int) -> int:
    return _BASE_SEED_BITS + 32 * int(stages) + 32 * len(tuple(shape)) + 32


def payload_bits(nblocks: int, stages: int, seed_bits: int, scale_bits: int,
                 searched: bool = True) -> int:
    seed = seed_bits if searched else 0
    return int(stages) * int(nblocks) * (seed + int(scale_bits))


def stored_bits_for_code(code: SeedCode) -> int:
    return payload_bits(code.nblocks, code.stages, code.seed_bits,
                        code.scale_bits, code.searched) + header_bits(code.shape, code.stages)


def bit_report(codes: dict, others: dict) -> dict:
    """Exact storage accounting over all parameters (weights and biases)."""
    coded_bits = sum(stored_bits_for_code(c) for c in codes.values())
    coded_params = sum(c.numel for c in codes.values())
    other_params = sum(int(np.asarray(v).size) for v in others.values())
    other_bits = other_params * OTHER_PARAM_BITS
    total_params = coded_params + other_params
    return {
        "params": total_params,
        "stored_bits": coded_bits + other_bits,
        "bits_per_weight": (coded_bits + other_bits) / total_params,
        "bits_per_weight_matrices_only": coded_bits / coded_params,
        "other_params": other_params,
        "coded_params": coded_params,
    }


def _write_name(buf: BinaryIO, name: str) -> None:
    raw = name.encode("ascii")
    if len(raw) > 255:
        raise ValueError(f"name too long: {name!r}")
    buf.write(_U8.pack(len(raw)))
    buf.write(raw)


def _read_name(buf: BinaryIO) -> str:
    n = _U8.unpack(buf.read(1))[0]
    raw = buf.read(n)
    if len(raw) != n:
        raise ValueError("truncated name")
    return raw.decode("ascii")


def _write_shape(buf: BinaryIO, shape) -> None:
    shape = tuple(int(d) for d in shape)
    buf.write(_U8.pack(len(shape)))
    for d in shape:
        buf.write(_U32.pack(d))


def _read_shape(buf: BinaryIO) -> tuple:
    ndim = _U8.unpack(buf.read(1))[0]
    dims = []
    for _ in range(ndim):
        raw = buf.read(4)
        if len(raw) != 4:
            raise ValueError("truncated shape")
        dims.append(_U32.unpack(raw)[0])
    return tuple(dims)


def dumps_model(setting: str, sizes, codes: dict, others: dict,
                meta: dict | None = None) -> bytes:
    """Serialize a fine-tuned encoded model to ``.sbl1`` bytes."""
    sizes = [int(s) for s in sizes]
    meta = dict(meta or {})
    buf = io.BytesIO()
    buf.write(MAGIC)
    buf.write(_U8.pack(VERSION))
    buf.write(_U8.pack(0))  # flags
    buf.write(_U8.pack(len(codes)))
    buf.write(_U8.pack(len(others)))
    buf.write(_U8.pack(len(sizes)))
    buf.write(_U8.pack(0))  # reserved
    for s in sizes:
        if not 0 <= s <= 65535:
            raise ValueError(f"architecture dim {s} does not fit in uint16")
        buf.write(_U16.pack(s))
    setting_raw = setting.encode("ascii")
    if len(setting_raw) > 255:
        raise ValueError("setting name too long")
    buf.write(_U8.pack(len(setting_raw)))
    buf.write(setting_raw)
    # Shared codec settings are taken from the first weight tensor.
    first = next(iter(codes.values()))
    buf.write(_U16.pack(int(first.block)))
    buf.write(_U8.pack(int(first.seed_bits)))
    buf.write(_U8.pack(int(first.scale_bits)))
    buf.write(_U8.pack(int(first.stages)))
    # Optional uint32 metadata fields (base_seed of layer 0, ft_steps).
    buf.write(_U32.pack(int(meta.get("base_seed", first.base_seed))))
    buf.write(_U32.pack(int(meta.get("ft_steps", 0))))

    for name, code in codes.items():
        if code.block != first.block or code.seed_bits != first.seed_bits \
                or code.scale_bits != first.scale_bits or code.stages != first.stages:
            raise ValueError("all weight tensors must share block/bit/stage settings")
        _write_name(buf, name)
        _write_shape(buf, code.shape)
        buf.write(_U64.pack(int(code.base_seed)))
        buf.write(_U8.pack(1 if code.searched else 0))
        for m in range(code.stages):
            buf.write(_F32.pack(float(code.amax[m])))
        n = code.stages * code.nblocks
        seed_bits = code.seed_bits if code.searched else 0
        buf.write(pack_ints(code.idx.reshape(-1), seed_bits))
        buf.write(pack_ints(code.q.reshape(-1), code.scale_bits))

    for name, value in others.items():
        arr = np.asarray(value)
        _write_name(buf, name)
        _write_shape(buf, arr.shape)
        raw = np.asarray(arr, dtype=np.float16).tobytes(order="C")
        buf.write(_U32.pack(len(raw)))
        buf.write(raw)
    return buf.getvalue()


def loads_model(data: bytes) -> dict:
    """Parse ``.sbl1`` bytes. Returns setting, sizes, codes, others, meta."""
    buf = io.BytesIO(data)
    magic = buf.read(4)
    if magic != MAGIC:
        raise ValueError(f"not an sbl1 file (magic={magic!r})")
    version = _U8.unpack(buf.read(1))[0]
    if version != VERSION:
        raise ValueError(f"unsupported sbl1 version {version}")
    _flags = _U8.unpack(buf.read(1))[0]
    n_codes = _U8.unpack(buf.read(1))[0]
    n_others = _U8.unpack(buf.read(1))[0]
    n_sizes = _U8.unpack(buf.read(1))[0]
    _reserved = _U8.unpack(buf.read(1))[0]
    sizes = [_U16.unpack(buf.read(2))[0] for _ in range(n_sizes)]
    slen = _U8.unpack(buf.read(1))[0]
    setting = buf.read(slen).decode("ascii")
    block = _U16.unpack(buf.read(2))[0]
    seed_bits = _U8.unpack(buf.read(1))[0]
    scale_bits = _U8.unpack(buf.read(1))[0]
    stages = _U8.unpack(buf.read(1))[0]
    base_seed = _U32.unpack(buf.read(4))[0]
    ft_steps = _U32.unpack(buf.read(4))[0]

    codes = {}
    for _ in range(n_codes):
        name = _read_name(buf)
        shape = _read_shape(buf)
        tensor_seed = _U64.unpack(buf.read(8))[0]
        searched = bool(_U8.unpack(buf.read(1))[0])
        amax = np.empty(stages, dtype=np.float32)
        for m in range(stages):
            amax[m] = _F32.unpack(buf.read(4))[0]
        numel = int(np.prod(shape))
        nblocks = -(-numel // block)
        n = stages * nblocks
        used_seed_bits = seed_bits if searched else 0
        idx_nbytes = packed_int_nbytes(n, used_seed_bits)
        q_nbytes = packed_int_nbytes(n, scale_bits)
        idx_raw = buf.read(idx_nbytes)
        q_raw = buf.read(q_nbytes)
        if len(idx_raw) != idx_nbytes or len(q_raw) != q_nbytes:
            raise ValueError(f"truncated payload for {name}")
        idx = unpack_ints(idx_raw, used_seed_bits, n).reshape(stages, nblocks)
        q = unpack_ints(q_raw, scale_bits, n).astype(np.int32).reshape(stages, nblocks)
        if not searched:
            # Ablation: candidate i is i mod K, same as subbit.codec.encode.
            idx = (np.arange(nblocks, dtype=np.int64) % (2 ** seed_bits))
            idx = np.broadcast_to(idx, (stages, nblocks)).copy()
        codes[name] = SeedCode(shape, block, seed_bits, scale_bits, stages,
                               int(tensor_seed), idx, q, amax, searched)

    others = {}
    for _ in range(n_others):
        name = _read_name(buf)
        shape = _read_shape(buf)
        nbytes = _U32.unpack(buf.read(4))[0]
        raw = buf.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError(f"truncated bias {name}")
        arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        others[name] = np.array(arr, dtype=np.float32)  # writable copy

    return {
        "setting": setting,
        "sizes": sizes,
        "codes": codes,
        "others": others,
        "meta": {"base_seed": base_seed, "ft_steps": ft_steps,
                 "block": block, "seed_bits": seed_bits,
                 "scale_bits": scale_bits, "stages": stages},
    }


def code_alphas(code: SeedCode) -> np.ndarray:
    return np.stack([dequantize_alpha(code.q[m], code.amax[m], code.scale_bits)
                     for m in range(code.stages)])
