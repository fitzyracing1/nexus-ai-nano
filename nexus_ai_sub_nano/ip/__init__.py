# Copyright (c) 2026 Joshua Almeida
"""Recover garbled IPv4 addresses from your own (synthetic) corrupted data.

Three tiny seed-coded models, each with a classical baseline:

* ``header``: IPv4 header bytes with bit flips, bursts or erased bytes.
* ``radio``: IP bits sent as BPSK/QPSK through AWGN plus simulated jamming.
* ``image``: rendered IP text with blur, noise and occlusion.

Everything here runs on synthetic data generated in this package. There is no
capture, sniffing or interception code, and "jamming" means adding simulated
noise to synthetic symbols.
"""
from .common import MODES, score_ips
from .evaluate import evaluate_mode, format_table, load_task_model

__all__ = ["MODES", "score_ips", "evaluate_mode", "format_table", "load_task_model"]
