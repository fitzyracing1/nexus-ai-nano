# Copyright (c) 2026 Joshua Almeida
"""Nexus AI Sub Nano: load the winning seed-coded MNIST models and run inference."""
from .model import LiteModel, available_settings, load, predict

__all__ = ["LiteModel", "available_settings", "load", "predict"]
__version__ = "0.1.0"
